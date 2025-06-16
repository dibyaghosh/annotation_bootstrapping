import flax.linen as nn
from lv3.models.big_vision_vit import TransformerHead, ViTEncoder
from lv3.models.big_vision_text_transformer import TextModel, LLM


class ImageModel(nn.Module):
    backbone: nn.Module
    head: nn.Module

    def __call__(self, images, train):
        tokens = self.backbone(images, train=train)
        return self.head(tokens, train=train)


class VLM(nn.Module):
    backbone: nn.Module
    llm: LLM

    def __call__(self, images, text, train):
        tokens = self.backbone(images, train=train)
        return self.llm(text=text, encoder_states=tokens, train=train)

    def sample(self, images, text, key, **sampling_kwargs):
        tokens = self.backbone(images, train=False)
        return self.llm.sample(
            text=text, encoder_states=tokens, key=key, **sampling_kwargs
        )
