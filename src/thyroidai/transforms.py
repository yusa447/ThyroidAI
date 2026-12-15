from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms


class UltrasoundImages(Dataset):
    def __init__(self, image_root, samples, config, training):
        self.image_root = image_root
        self.samples = samples
        self.size = config["input_size"]
        augmentation = config["augmentation"]
        steps = []
        if training:
            steps.extend([
                transforms.RandomHorizontalFlip(augmentation["horizontal_flip_p"]),
                transforms.RandomAffine(
                    augmentation["rotation_degrees"],
                    translate=[augmentation["translate_fraction"]] * 2,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ColorJitter(
                    brightness=augmentation["brightness_contrast"],
                    contrast=augmentation["brightness_contrast"],
                ),
            ])
        steps.extend([transforms.ToTensor(), transforms.Normalize(config["mean"], config["std"])])
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(self.image_root / sample.file) as image:
            image = ImageOps.pad(image.convert("RGB"), (self.size, self.size))
        return self.transform(image), sample.label
