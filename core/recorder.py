#作用是音频录制，对于aliyun asr来说，边录制边stt，但对于其他来说，是先保存成文件再推送给asr模型，通过实现子类的方式（fay_booter.py 上有实现）来管理音频流的来源
import audioop
import math
import time
import threading
import os
import traceback
from abc import abstractmethod
from queue import Queue

from asr.ali_nls import ALiNls
from asr.funasr import FunASR
from core import wsa_server
from scheduler.thread_manager import MyThread
from utils import util
from utils import config_util as cfg
import numpy as np
import tempfile
import wave
from core import fay_core
from core import interact
from core import stream_manager

# 麦克风启动时间 (秒)
_ATTACK = 0.1
# 麦克风释放时间 (秒)
_RELEASE = 0.5


class Recorder:

    def __init__(self, fay):
        self.__fay = fay
        self.__running = True
        self.__processing = False
        self.__history_level = []
        self.__history_data = []
        self.__dynamic_threshold = 0.5  # 声音识别的音量阈值

        self.__MAX_LEVEL = 25000
        self.__MAX_BLOCK = 100
        
        # Edit by xszyou in 20230516:增加本地asr
        self.ASRMode = cfg.ASR_mode
        self.__aLiNls = None
        self.is_awake = False
        self.wakeup_matched = False
        if cfg.config['source']['wake_word_enabled']:
            self.timer = threading.Timer(60, self.reset_wakeup_status)  # 60秒后执行reset_wakeup_status方法
        self.username = 'User'  # 默认用户，子类实现时会重写
        self.channels = 1
        self.sample_rate = 16000
        self.is_reading = False
        self.stream = None

        self.__last_ws_notify_time = 0
        self.__ws_notify_interval = 0.5  # 最小通知间隔（秒）
        self.__ws_notify_thread = None

    def asrclient(self):
        if self.ASRMode == "ali":
            asrcli = ALiNls(self.username)
        elif self.ASRMode == "funasr" or self.ASRMode == "sensevoice":
            asrcli = FunASR(self.username)
        return asrcli

    def save_buffer_to_file(self, buffer):
        """保存音频缓冲区到WAV文件"""
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="cache_data")
        wf = wave.open(temp_file.name, 'wb')
        wf.setnchannels(1)
        wf.setsampwidth(2)  
        wf.setframerate(16000)
        wf.writeframes(buffer)
        wf.close()
        return temp_file.name

    def __get_history_average(self, number):
        total = 0
        num = 0
        for i in range(len(self.__history_level) - 1, -1, -1):
            level = self.__history_level[i]
            total += level
            num += 1
            if num >= number:
                break
        return total / num

    def __get_history_percentage(self, number):
        return (self.__get_history_average(number) / self.__MAX_LEVEL) * 1.05 + 0.02

    def reset_wakeup_status(self):
        self.wakeup_matched = False  
        with fay_core.auto_play_lock:
            fay_core.can_auto_play = True

    def __waitingResult(self, iat, audio_data):
        """等待ASR识别结果"""
        self.__processing = True
        t = time.time()
        tm = time.time()
        
        print(f"=== DEBUG __waitingResult ===")
        print(f"ASR模式: {self.ASRMode}")
        
        # 检查音频数据类型
        if isinstance(audio_data, np.ndarray):
            print(f"音频数据形状: {audio_data.shape}, 类型: {audio_data.dtype}, 大小: {audio_data.size}")
            # 转换为bytes用于保存
            if audio_data.dtype != np.int16:
                audio_data = audio_data.astype(np.int16)
            audio_bytes = audio_data.tobytes()
        elif isinstance(audio_data, (bytes, bytearray)):
            audio_bytes = bytes(audio_data)
            print(f"音频数据bytes大小: {len(audio_bytes)} bytes")
        else:
            print(f"警告：未知的音频数据类型: {type(audio_data)}")
            audio_bytes = b""
        
        if self.ASRMode == "funasr" or self.ASRMode == "sensevoice":
            print("调用save_buffer_to_file...")
            if len(audio_bytes) > 0:
                file_url = self.save_buffer_to_file(audio_bytes)
                print(f"保存的文件路径: {file_url}")
                print(f"文件是否存在: {os.path.exists(file_url)}")
                print(f"文件大小: {os.path.getsize(file_url) if os.path.exists(file_url) else 0}")
                
                print("调用send_url...")
                if self.__aLiNls:
                    self.__aLiNls.send_url(file_url)
                    print("send_url调用完成")
                else:
                    print("错误：__aLiNls为None")
            else:
                print("错误：音频数据为空")
        
        # 等待结果返回
        while not iat.done and time.time() - t < 3:  # 增加等待时间
            time.sleep(0.01)
        
        text = iat.finalResults
        util.printInfo(1, self.username, "语音处理完成！ 耗时: {} ms".format(math.floor((time.time() - tm) * 1000)))
        
        if len(text) > 0:
            if cfg.config['source']['wake_word_enabled']:
                # 普通唤醒模式
                if cfg.config['source']['wake_word_type'] == 'common':
                    # 判断是否需要进行唤醒词检测
                    # 1. 未唤醒状态需要检测
                    # 2. 已唤醒但系统正在播放时也需要检测（用于打断）
                    if not self.wakeup_matched or (self.wakeup_matched and self.__fay.speaking):
                        # 记录是否为打断场景
                        is_interrupt = self.wakeup_matched and self.__fay.speaking

                        # 唤醒词判断
                        wake_word = cfg.config['source']['wake_word']
                        wake_word_list = wake_word.split(',')
                        wake_up = False
                        for word in wake_word_list:
                            if word in text:
                                wake_up = True
                                break

                        if wake_up:
                            # 如果是打断场景，先清除当前播放
                            if is_interrupt:
                                util.printInfo(1, self.username, "检测到唤醒词，打断当前播放")
                                stream_manager.new_instance().clear_Stream_with_audio(self.username)
                            else:
                                util.printInfo(1, self.username, "唤醒成功！")

                            # 发送唤醒成功的UI提示
                            if wsa_server.get_web_instance().is_connected(self.username):
                                wsa_server.get_web_instance().add_cmd({"panelMsg": "唤醒成功！", "Username": self.username, 'robot': f'{cfg.fay_url}/robot/Listening.jpg'})
                            if wsa_server.get_instance().is_connected(self.username):
                                content = {'Topic': 'human', 'Data': {'Key': 'log', 'Value': "唤醒成功！"}, 'Username': self.username, 'robot': f'{cfg.fay_url}/robot/Listening.jpg'}
                                wsa_server.get_instance().add_cmd(content)

                            self.wakeup_matched = True  # 唤醒成功
                            with fay_core.auto_play_lock:
                                fay_core.can_auto_play = False

                            # 使用状态管理器处理唤醒回复
                            from utils.stream_state_manager import get_state_manager
                            state_manager = get_state_manager()
                            state_manager.start_new_session(self.username, "auto_play")

                            intt = interact.Interact("auto_play", 2, {'user': self.username, 'text': "在呢，你说？", "isfirst": True, "isend": True})
                            self.__fay.on_interact(intt)
                            # 只在非打断场景下清除流，打断场景已在第133行清除过
                            if not is_interrupt:
                                stream_manager.new_instance().clear_Stream_with_audio(self.username)
                            self.__processing = False
                            if hasattr(self, 'timer') and self.timer:
                                self.timer.cancel()  # 取消之前的计时器任务
                            # 重新创建并启动timer
                            self.timer = threading.Timer(60, self.reset_wakeup_status)
                            self.timer.start()
                        else:
                            # 没有检测到唤醒词
                            if not is_interrupt:  # 只有真正的未唤醒状态才显示"待唤醒"
                                util.printInfo(1, self.username, "[!] 待唤醒！")
                                if wsa_server.get_web_instance().is_connected(self.username):
                                    wsa_server.get_web_instance().add_cmd({"panelMsg": "[!] 待唤醒！", "Username": self.username, 'robot': f'{cfg.fay_url}/robot/Normal.jpg'})
                                if wsa_server.get_instance().is_connected(self.username):
                                    content = {'Topic': 'human', 'Data': {'Key': 'log', 'Value': "[!] 待唤醒！"}, 'Username': self.username, 'robot': f'{cfg.fay_url}/robot/Normal.jpg'}
                                    wsa_server.get_instance().add_cmd(content)
                            # 如果是打断场景但没有唤醒词，什么都不做（忽略输入）
                            # 无论是否检测到唤醒词，都要重置处理状态，避免阻塞后续语音识别
                            self.__processing = False
                    else:
                        # 已唤醒且不在播放，正常处理用户输入
                        self.on_speaking(text)
                        self.__processing = False
                        if hasattr(self, 'timer') and self.timer:
                            self.timer.cancel()  # 取消之前的计时器任务
                            self.timer = threading.Timer(60, self.reset_wakeup_status)  # 重设计时器为60秒
                            self.timer.start()
                
                # 前置唤醒词模式
                elif cfg.config['source']['wake_word_type'] == 'front':
                    wake_word = cfg.config['source']['wake_word']
                    wake_word_list = wake_word.split(',')
                    wake_up = False
                    for word in wake_word_list:
                        if text.startswith(word):
                            wake_up_word = word
                            wake_up = True
                            break
                    if wake_up:
                        util.printInfo(1, self.username, "唤醒成功！")
                        if wsa_server.get_web_instance().is_connected(self.username):
                            wsa_server.get_web_instance().add_cmd({"panelMsg": "唤醒成功！", "Username": self.username, 'robot': f'{cfg.fay_url}/robot/Listening.jpg'})
                        if wsa_server.get_instance().is_connected(self.username):
                            content = {'Topic': 'human', 'Data': {'Key': 'log', 'Value': "唤醒成功！"}, 'Username': self.username, 'robot': f'{cfg.fay_url}/robot/Listening.jpg'}
                            wsa_server.get_instance().add_cmd(content)
                        question = text  # [len(wake_up_word):].lstrip()不去除唤醒词
                        stream_manager.new_instance().clear_Stream_with_audio(self.username)
                        time.sleep(0.3)
                        self.on_speaking(question)
                        self.__processing = False
                    else:
                        util.printInfo(1, self.username, "[!] 待唤醒！")
                        if wsa_server.get_web_instance().is_connected(self.username):
                            wsa_server.get_web_instance().add_cmd({"panelMsg": "[!] 待唤醒！", "Username": self.username, 'robot': f'{cfg.fay_url}/robot/Normal.jpg'})
                        if wsa_server.get_instance().is_connected(self.username):
                            content = {'Topic': 'human', 'Data': {'Key': 'log', 'Value': "[!] 待唤醒！"}, 'Username': self.username, 'robot': f'{cfg.fay_url}/robot/Normal.jpg'}
                            wsa_server.get_instance().add_cmd(content)
                        # 未命中前置唤醒词时需要释放处理状态，避免麦克风阻塞
                        self.__processing = False
            else:
                # 非唤醒模式
                self.on_speaking(text)
                self.__processing = False
        else:
            self.__processing = False
            util.printInfo(1, self.username, "[!] 语音未检测到内容！")
            self.__dynamic_threshold = self.__get_history_percentage(30)
            if wsa_server.get_web_instance().is_connected(self.username):
                wsa_server.get_web_instance().add_cmd({"panelMsg": "", 'Username': self.username, 'robot': f'{cfg.fay_url}/robot/Normal.jpg'})
            if wsa_server.get_instance().is_connected(self.username):
                content = {'Topic': 'human', 'Data': {'Key': 'log', 'Value': ""}, 'Username': self.username, 'robot': f'{cfg.fay_url}/robot/Normal.jpg'}
                wsa_server.get_instance().add_cmd(content)

    def __record(self):
        """主录音循环"""
        try:
            stream = self.get_stream()  # 通过此方法的阻塞来让程序往下执行
        except Exception as e:
            print(f"获取音频流失败: {e}")
            util.printInfo(1, self.username, "请检查设备是否有误，再重新启动!")
            return
        
        isSpeaking = False
        last_mute_time = time.time()  # 用户上次说话完话的时刻，用于VAD的开始判断
        last_speaking_time = time.time()  # 用户上次说话的时刻，用于VAD的结束判断
        data = None
        concatenated_audio = bytearray()
        audio_data_list = []
        
        while self.__running:
            try:
                cfg.load_config()
                record = cfg.config['source']['record']
                if not record['enabled'] and not self.is_remote():
                    time.sleep(1)
                    continue
                self.is_reading = True
                data = stream.read(1024, exception_on_overflow=False)
                self.is_reading = False
            except Exception as e:
                data = None
                print(f"录音读取错误: {e}")
                util.log(1, "请检查录音设备是否有误，再重新启动!")
                self.__running = False
            
            # 确保data不是None
            if data is None:
                continue
            
            # 确保data是bytes类型
            if isinstance(data, np.ndarray):
                data = data.tobytes()
            elif not isinstance(data, (bytes, bytearray)):
                print(f"警告：未知的音频数据类型: {type(data)}")
                continue
            
            # 是否可以拾音，不可以就丢弃录音
            can_listen = True
            # 没有开唤醒，但面板或数字人正在播音时不能拾音
            if cfg.config['source']['wake_word_enabled'] == False and self.__fay.speaking == True:
                can_listen = False

            if can_listen == False:  # 丢弃录音
                continue

            # 计算音量是否满足激活拾音
            try:
                level = audioop.rms(data, 2)
            except:
                # 如果audioop.rms失败，使用其他方法计算音量
                try:
                    audio_array = np.frombuffer(data, dtype=np.int16)
                    level = np.sqrt(np.mean(audio_array**2))
                except:
                    level = 0
            
            if len(self.__history_data) >= 10:  # 保存激活前的音频，以免信息丢失
                self.__history_data.pop(0)
            if len(self.__history_level) >= 500:
                self.__history_level.pop(0)
            self.__history_data.append(data)
            self.__history_level.append(level)
            
            percentage = level / self.__MAX_LEVEL if self.__MAX_LEVEL > 0 else 0
            history_percentage = self.__get_history_percentage(30)
            
            if history_percentage > self.__dynamic_threshold:
                self.__dynamic_threshold += (history_percentage - self.__dynamic_threshold) * 0.0025
            elif history_percentage < self.__dynamic_threshold:
                self.__dynamic_threshold += (history_percentage - self.__dynamic_threshold) * 1
            
            # 用户正在说话，激活拾音
            try:
                if percentage > self.__dynamic_threshold:
                    last_speaking_time = time.time()

                    if not self.__processing and not isSpeaking and time.time() - last_mute_time > _ATTACK:
                        isSpeaking = True  # 用户正在说话
                        util.printInfo(1, self.username, "聆听中...")
                        self.__notify_listening_status()  # 使用新方法发送通知
                        concatenated_audio.clear()
                        self.__aLiNls = self.asrclient()
                        task_id = self.__aLiNls.start()
                        
                        # 等待ASR连接建立
                        for _ in range(50):  # 最多等待5秒
                            if self.__aLiNls.started:
                                break
                            time.sleep(0.1)
                        
                        # 发送激活前的音频数据
                        for i in range(len(self.__history_data) - 1):
                            buf = self.__history_data[i]
                            processed = self.__process_audio_data(buf, self.channels)
                            if isinstance(processed, np.ndarray) and processed.size > 0:
                                audio_data_list.append(processed)
                                if self.ASRMode == "ali":
                                    self.__aLiNls.send(processed.tobytes())
                                else:
                                    concatenated_audio.extend(processed.tobytes())
                        self.__history_data.clear()
                else:  # 结束拾音
                    last_mute_time = time.time()
                    if isSpeaking:
                        if time.time() - last_speaking_time > _RELEASE:
                            isSpeaking = False
                            
                            # 先处理音频数据
                            if audio_data_list:
                                mono_data = self.__concatenate_audio_data(audio_data_list)
                                if mono_data.size > 0:
                                    self.__waitingResult(self.__aLiNls, mono_data)
                                    self.__save_audio_to_wav(mono_data, self.sample_rate, "cache_data/input.wav")
                            
                            # 然后结束ASR
                            if self.__aLiNls:
                                self.__aLiNls.end()
                            
                            util.printInfo(1, self.username, "语音处理中...")
                            audio_data_list = []
                
                # 拾音中
                if isSpeaking:
                    processed = self.__process_audio_data(data, self.channels)
                    if isinstance(processed, np.ndarray) and processed.size > 0:
                        audio_data_list.append(processed)
                        if self.ASRMode == "ali":
                            self.__aLiNls.send(processed.tobytes())
                        else:
                            concatenated_audio.extend(processed.tobytes())
                            
            except Exception as e:
                error_msg = f"录音失败: {str(e)}"
                util.printInfo(1, self.username, error_msg)
                print(f"详细错误信息: {traceback.format_exc()}")

    # 异步发送 WebSocket 通知
    def __notify_listening_status(self):
        current_time = time.time()
        if current_time - self.__last_ws_notify_time < self.__ws_notify_interval:
            return
        
        def send_ws_notification():
            try:
                if wsa_server.get_web_instance().is_connected(self.username):
                    wsa_server.get_web_instance().add_cmd({
                        "panelMsg": "聆听中...",
                        'Username': self.username,
                        'robot': f'{cfg.fay_url}/robot/Listening.jpg'
                    })
                if wsa_server.get_instance().is_connected(self.username):
                    content = {
                        'Topic': 'human',
                        'Data': {'Key': 'log', 'Value': "聆听中..."},
                        'Username': self.username,
                        'robot': f'{cfg.fay_url}/robot/Listening.jpg'
                    }
                    wsa_server.get_instance().add_cmd(content)
            except Exception as e:
                util.log(1, f"发送 WebSocket 通知失败: {e}")
        
        # 如果之前的通知线程还在运行，就不启动新的
        if self.__ws_notify_thread is None or not self.__ws_notify_thread.is_alive():
            self.__ws_notify_thread = threading.Thread(target=send_ws_notification)
            self.__ws_notify_thread.daemon = True
            self.__ws_notify_thread.start()
            self.__last_ws_notify_time = current_time

    def __save_audio_to_wav(self, data, sample_rate, filename):
        """保存音频数据到WAV文件"""
        try:
            # 确保数据类型为 int16
            if not isinstance(data, np.ndarray):
                print(f"错误：音频数据不是NumPy数组: {type(data)}")
                return
            
            if data.dtype != np.int16:
                data = data.astype(np.int16)
            
            # 打开 WAV 文件
            with wave.open(filename, 'wb') as wf:
                # 设置音频参数
                n_channels = 1  # 单声道
                sampwidth = 2   # 16 位音频，每个采样点 2 字节
                wf.setnchannels(n_channels)
                wf.setsampwidth(sampwidth)
                wf.setframerate(sample_rate)
                wf.writeframes(data.tobytes())
        except Exception as e:
            print(f"保存WAV文件错误: {e}")

    def __concatenate_audio_data(self, audio_data_list):
        """将音频数据列表连接为一个数组"""
        try:
            # 筛选有效的NumPy数组
            valid_arrays = []
            for arr in audio_data_list:
                if isinstance(arr, np.ndarray) and arr.size > 0:
                    valid_arrays.append(arr)
            
            if not valid_arrays:
                return np.array([], dtype=np.int16)
            
            # 连接所有数组
            return np.concatenate(valid_arrays)
        except Exception as e:
            print(f"连接音频数据错误: {e}")
            return np.array([], dtype=np.int16)
    
    def __process_audio_data(self, data, channels):
        """处理音频数据，转换为单声道int16 NumPy数组"""
        try:
            # 如果data已经是NumPy数组
            if isinstance(data, np.ndarray):
                # 确保是int16类型
                if data.dtype != np.int16:
                    data = data.astype(np.int16)
                
                # 检查数组形状
                if len(data.shape) == 1:
                    # 已经是单声道，直接返回
                    return data
                elif len(data.shape) == 2 and data.shape[1] == channels:
                    # 多声道，转换为单声道
                    mono_data = np.mean(data, axis=1).astype(np.int16)
                    return mono_data
                else:
                    # 其他形状，尝试展平
                    return data.flatten().astype(np.int16)
            
            # 如果data是bytes或bytearray
            elif isinstance(data, (bytes, bytearray)):
                if len(data) == 0:
                    return np.array([], dtype=np.int16)
                
                # 将字节数据转换为numpy数组
                data_array = np.frombuffer(data, dtype=np.int16)
                
                # 如果是多声道，转换为单声道
                if channels > 1 and len(data_array) % channels == 0:
                    data_array = np.reshape(data_array, (-1, channels))
                    mono_data = np.mean(data_array, axis=1).astype(np.int16)
                    return mono_data
                else:
                    # 单声道或无法整除，直接返回
                    return data_array.astype(np.int16)
            
            else:
                # 未知类型
                print(f"警告：未知的音频数据类型: {type(data)}")
                return np.array([], dtype=np.int16)
                
        except Exception as e:
            print(f"处理音频数据错误: {e}")
            return np.array([], dtype=np.int16)
    
    def set_processing(self, processing):
        self.__processing = processing

    def start(self):
        MyThread(target=self.__record).start()

    def stop(self):
        self.__running = False

    @abstractmethod
    def on_speaking(self, text):
        pass

    # TODO Edit by xszyou on 20230113:把流的获取方式封装出来方便实现麦克风录制及网络流等不同的流录制子类
    @abstractmethod
    def get_stream(self):
        pass

    @abstractmethod
    def is_remote(self):
        pass