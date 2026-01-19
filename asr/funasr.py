"""
感谢北京中科大脑神经算法工程师张聪聪提供funasr集成代码
"""
from threading import Thread
import websocket
import json
import time
import ssl
import _thread as thread
import os

from core import wsa_server
from utils import config_util as cfg
from utils import util

class FunASR:
    # 初始化
    def __init__(self, username):
        self.__URL = "ws://{}:{}".format(cfg.local_asr_ip, cfg.local_asr_port)
        self.__ws = None
        self.__connected = False
        self.__frames = []
        self.__state = 0
        self.__closing = False
        self.__task_id = ''
        self.done = False
        self.finalResults = ""
        self.__reconnect_delay = 1
        self.__reconnecting = False
        self.username = username
        self.started = True

    
    # 收到websocket消息的处理
    def on_message(self, ws, message):
        try:
            self.done = True
            # 解析JSON响应
            if isinstance(message, str):
                try:
                    data = json.loads(message)
                    # 处理不同的响应格式
                    if "text" in data:
                        self.finalResults = data["text"]
                    elif "result" in data:
                        self.finalResults = data["result"]
                    else:
                        self.finalResults = str(message)
                except json.JSONDecodeError:
                    self.finalResults = message
            else:
                self.finalResults = str(message)
                
            # 发送到Web界面
            if wsa_server.get_web_instance().is_connected(self.username):
                wsa_server.get_web_instance().add_cmd({"panelMsg": self.finalResults, "Username" : self.username})
            if wsa_server.get_instance().is_connected(self.username):
                content = {'Topic': 'human', 'Data': {'Key': 'log', 'Value': self.finalResults}, 'Username' : self.username}
                wsa_server.get_instance().add_cmd(content)
   
        except Exception as e:
            print(f"处理消息错误: {e}")

        if self.__closing:
            try:
                self.__ws.close()
            except Exception as e:
                print(e)

    # 收到websocket错误的处理
    def on_close(self, ws, code, msg):
        self.__connected = False
        util.printInfo(1, self.username, f"FunASR连接关闭: {msg}")
        self.__ws = None

    # 收到websocket错误的处理
    def on_error(self, ws, error):
        self.__connected = False
        util.printInfo(1, self.username, f"FunASR连接错误: {error}")
        self.__ws = None

    #重连
    def __attempt_reconnect(self):
        if not self.__reconnecting:
            self.__reconnecting = True
            util.log(1, "尝试重连funasr...")
            while not self.__connected:
                time.sleep(self.__reconnect_delay)
                self.start()
                self.__reconnect_delay *= 2  
            self.__reconnect_delay = 1  
            self.__reconnecting = False


    # 收到websocket连接建立的处理
    def on_open(self, ws):
        self.__connected = True
        util.printInfo(1, self.username, "FunASR连接成功")

        def run(*args):
            while self.__connected:
                try:
                    if len(self.__frames) > 0:
                        frame = self.__frames[0]
                        self.__frames.pop(0)
                        
                        if isinstance(frame, dict):
                            ws.send(json.dumps(frame))
                            util.printInfo(1, self.username, f"发送配置: {frame}")
                        elif isinstance(frame, bytes):
                            ws.send(frame, websocket.ABNF.OPCODE_BINARY)
                            util.printInfo(1, self.username, f"发送音频数据: {len(frame)} bytes")
                            
                except Exception as e:
                    print(f"发送数据错误: {e}")
                time.sleep(0.01)  # 减少延迟

        thread.start_new_thread(run, ())

    def __connect(self):
        self.finalResults = ""
        self.done = False
        self.__frames.clear()
        websocket.enableTrace(False)
        self.__ws = websocket.WebSocketApp(self.__URL, 
                                         on_message=self.on_message,
                                         on_close=self.on_close,
                                         on_error=self.on_error)
        self.__ws.on_open = self.on_open

        self.__ws.run_forever(sslopt={"cert_reqs": ssl.CERT_NONE})

    def add_frame(self, frame):
        self.__frames.append(frame)

    def send(self, buf):
        """发送音频二进制数据"""
        if isinstance(buf, bytes):
            self.__frames.append(buf)
        else:
            util.printInfo(1, self.username, f"警告: 发送的数据不是bytes类型: {type(buf)}")

    def send_url(self, url):
        """修改：读取文件并发送音频数据，而不是文件路径"""
        util.printInfo(1, self.username, f"读取音频文件: {url}")
        
        try:
            # 检查文件是否存在
            if not os.path.exists(url):
                util.printInfo(1, self.username, f"文件不存在: {url}")
                return
            
            # 读取音频文件
            with open(url, 'rb') as f:
                audio_data = f.read()
            
            util.printInfo(1, self.username, f"读取到音频数据: {len(audio_data)} bytes")
            
            # 发送音频数据
            if self.__connected and self.__ws:
                self.__ws.send(audio_data, websocket.ABNF.OPCODE_BINARY)
                util.printInfo(1, self.username, "音频数据已发送")
            else:
                # 如果连接未就绪，缓存数据
                self.__frames.append(audio_data)
                util.printInfo(1, self.username, "音频数据已缓存等待发送")
                
        except Exception as e:
            util.printInfo(1, self.username, f"读取/发送音频文件错误: {e}")

    def start(self):
        """启动连接"""
        Thread(target=self.__connect, args=[]).start()
        # 等待连接建立
        for _ in range(50):  # 最多等待5秒
            if self.__connected:
                break
            time.sleep(0.1)
        
        if self.__connected:
            data = {
                'vad_need': False,
                'state': 'StartTranscription'
            }
            self.add_frame(data)
        else:
            util.printInfo(1, self.username, "FunASR连接未建立")

    def end(self):
        """结束识别"""
        if self.__connected and self.__ws:
            try:
                # 先发送所有缓存的数据
                while len(self.__frames) > 0:
                    frame = self.__frames.pop(0)
                    if isinstance(frame, dict):
                        self.__ws.send(json.dumps(frame))
                    elif isinstance(frame, bytes):
                        self.__ws.send(frame, websocket.ABNF.OPCODE_BINARY)
                
                # 发送停止消息
                frame = {'vad_need': False, 'state': 'StopTranscription'}
                self.__ws.send(json.dumps(frame))
                
                util.printInfo(1, self.username, "FunASR识别结束")
                
            except Exception as e:
                util.printInfo(1, self.username, f"结束识别错误: {e}")
        
        self.__closing = True
        self.__connected = False