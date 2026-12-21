"""The same IFCB image preparation is used for training and inference."""
from PIL import Image, ImageOps, ImageStat
from torchvision import transforms

IMAGE_SIZE = 224

def resize_and_pad(image):
    """Shrink if needed, keep aspect ratio, and center-pad to 224 x 224."""
    image = image.convert("RGB")
    # The median intensity is a simple estimate of the background.
    background = tuple(int(x) for x in ImageStat.Stat(image).median)
    image.thumbnail((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    width, height = image.size
    left = (IMAGE_SIZE - width) // 2
    top = (IMAGE_SIZE - height) // 2
    return ImageOps.expand(image, (left, top, IMAGE_SIZE-width-left,
                                   IMAGE_SIZE-height-top), fill=background)

transform = transforms.Compose([
    transforms.Lambda(resize_and_pad),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
