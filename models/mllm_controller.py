"""
MLLM控制器: 调用Qwen2.5-VL / GPT-4V等模型进行推理
"""

import os
import json
import logging
import base64
from io import BytesIO
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


class MLLMController:
    """
    MLLM控制器 - 封装多模态大模型调用
    
    支持:
    - OpenAI API (GPT-4V)
    - DashScope API (Qwen-VL)
    - 本地部署 (vLLM / transformers)
    """
    
    def __init__(self, config: OmegaConf):
        self.config = config
        self.provider = config.provider
        self.model = config.model
        self.temperature = config.temperature
        self.max_tokens = config.max_tokens
        
        # API客户端
        self.client = None
        self._init_client()
    
    def _init_client(self):
        """初始化API客户端"""
        if self.provider == "openai":
            import openai
            api_key = self.config.api_key or os.environ.get("OPENAI_API_KEY")
            self.client = openai.OpenAI(api_key=api_key)
            if self.config.base_url:
                self.client.base_url = self.config.base_url
            logger.info(f"MLLM client: OpenAI ({self.model})")
        
        elif self.provider == "dashscope":
            import openai
            api_key = self.config.api_key or os.environ.get("DASHSCOPE_API_KEY")
            self.client = openai.OpenAI(
                api_key=api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )
            logger.info(f"MLLM client: DashScope ({self.model})")
        
        elif self.provider == "local":
            self._init_local_model()
        
        else:
            logger.warning(f"Unknown MLLM provider: {self.provider}")
    
    def _init_local_model(self):
        """初始化本地模型"""
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
            import torch
            
            self.local_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            self.local_processor = AutoProcessor.from_pretrained(self.model)
            logger.info(f"Local MLLM loaded: {self.model}")
        except Exception as e:
            logger.error(f"Failed to load local model: {e}")
            self.local_model = None
    
    def generate(self, prompt: str, image=None, **kwargs) -> str:
        """
        生成回复
        
        Args:
            prompt: 输入提示文本
            image: PIL Image / numpy array (可选)
        
        Returns:
            模型生成的文本
        """
        if self.provider in ("openai", "dashscope"):
            return self._api_generate(prompt, image)
        elif self.provider == "local":
            return self._local_generate(prompt, image)
        else:
            return self._fallback_generate(prompt)
    
    def _api_generate(self, prompt: str, image=None) -> str:
        """通过API生成"""
        messages = []
        
        # 构建消息内容
        content = []
        
        if image is not None:
            # 编码图像为base64
            img_b64 = self._encode_image(image)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
            })
        
        content.append({"type": "text", "text": prompt})
        
        messages.append({
            "role": "user",
            "content": content,
        })
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content
        
        except Exception as e:
            logger.error(f"API call failed: {e}")
            return f"Error: {str(e)}"
    
    def _local_generate(self, prompt: str, image=None) -> str:
        """本地模型生成"""
        if not hasattr(self, 'local_model') or self.local_model is None:
            return self._fallback_generate(prompt)
        
        try:
            import torch
            
            # 处理输入
            messages = [{"role": "user", "content": []}]
            
            if image is not None:
                if isinstance(image, np.ndarray):
                    image = Image.fromarray(image)
                messages[0]["content"].append({"type": "image", "image": image})
            
            messages[0]["content"].append({"type": "text", "text": prompt})
            
            text = self.local_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            inputs = self.local_processor(
                text=[text],
                images=[image] if image else None,
                return_tensors="pt",
            ).to(self.local_model.device)
            
            with torch.no_grad():
                output_ids = self.local_model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            
            output = self.local_processor.batch_decode(
                output_ids[:, inputs.input_ids.shape[1]:],
                skip_special_tokens=True,
            )[0]
            
            return output
        
        except Exception as e:
            logger.error(f"Local generation failed: {e}")
            return self._fallback_generate(prompt)
    
    def _fallback_generate(self, prompt: str) -> str:
        """Fallback: 基于规则的简单响应"""
        # 尝试从prompt中提取意图
        if "turn_left" in prompt.lower() or "left" in prompt.lower():
            return "Action: turn_left\nConfidence: 0.5"
        elif "turn_right" in prompt.lower() or "right" in prompt.lower():
            return "Action: turn_right\nConfidence: 0.5"
        elif "stop" in prompt.lower():
            return "Action: stop\nConfidence: 0.5"
        else:
            return "Action: move_forward\nConfidence: 0.5"
    
    def _encode_image(self, image) -> str:
        """将图像编码为base64"""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # 缩小图像以减少token消耗
        max_size = 512
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
            image = image.resize(new_size, Image.LANCZOS)
        
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
