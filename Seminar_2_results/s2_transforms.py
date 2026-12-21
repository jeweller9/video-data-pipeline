import torch
import torch.nn.functional as F

def prepare_clip(frames, crop=(0, 280, 720), size=224):
    if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != torch.uint8:
        raise ValueError("Ожидается uint8 тензор T × 3 × H × W")
    top, left, side = crop
    height, width = frames.shape[-2:]
    if size < 1 or side < 1 or min(top, left) < 0 or top + side > height or left + side > width:
        raise ValueError("Недопустимая область или размер")
    # TODO 2: обрезка, изменение размера, масштаб значений, перестановка осей.
    square = frames[:, :, top:top+side, left:left+side].to(torch.float32)
    resized = F.interpolate(square, size=(size,size), mode="bilinear", align_corners=False, antialias=True)
    return (resized / 255).permute(1,0,2,3).contiguous()
