import requests
import time
import os
from utils import util
from utils import config_util as cfg

class Speech:
    """CosyVoice TTS适配类（兼容Fay TTS接口规范）"""
    def __init__(self):
        self.tts_host = cfg.system_config.get("key", "cosyvoice_tts_host", fallback="10.214.131.217")
        self.tts_port = cfg.system_config.get("key", "cosyvoice_tts_port", fallback=10198)
        self.tts_url = f"http://{self.tts_host}:{self.tts_port}/tts"
        self.__history_data = []
        self.default_prompt_text = cfg.system_config.get("key", "cosyvoice_default_prompt_text", fallback="保存之前的代码片段")
        self.default_prompt_wav = cfg.system_config.get("key", "cosyvoice_default_prompt_wav", fallback="./kdy.wav")

    def connect(self):
        util.log(1, "CosyVoice TTS 服务已初始化")

    def close(self):
        pass

    def __get_history(self, text, style):
        for data in self.__history_data:
            if data[0] == text and data[1] == style:
                return data[2]
        return None

    def to_sample(self, text, style):
        history = self.__get_history(text, style)
        if history is not None:
            return history

        files = {}
        data = {
            "text": text,
            "prompt_text": self.default_prompt_text
        }

        prompt_file_handle = None
        if os.path.exists(self.default_prompt_wav):
            try:
                prompt_file_handle = open(self.default_prompt_wav, "rb")
                files["prompt_wav"] = prompt_file_handle
            except Exception as e:
                util.log(1, f"打开参考音频失败: {e}")
        else:
            util.log(1, f"默认参考音频文件不存在：{self.default_prompt_wav}")

        try:
            response = requests.post(
                self.tts_url,
                data=data,
                files=files if files else None,
                timeout=60
            )

            # 确保关闭文件句柄
            if prompt_file_handle:
                prompt_file_handle.close()

            if response.status_code != 200:
                util.log(1, f"[x] CosyVoice TTS 调用失败: {response.status_code} - {response.text}")
                return None

            # ✅ 关键修复：直接保存原始响应为 .wav 文件（假设接口返回的是完整WAV）
            os.makedirs("./samples", exist_ok=True)
            file_url = f'./samples/sample-{int(time.time() * 1000)}.wav'
            
            with open(file_url, 'wb') as f:
                f.write(response.content)  # 直接写入，不解析也不重打包

            self.__history_data.append((text, style, file_url))
            util.log(1, f"[√] CosyVoice TTS 生成成功: {file_url}")
            return file_url

        except Exception as e:
            if prompt_file_handle:
                prompt_file_handle.close()
            util.log(1, f"[x] CosyVoice TTS 异常: {str(e)}")
            return None