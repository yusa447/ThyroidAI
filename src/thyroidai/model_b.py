from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(config, stage, from_b1):
    weights = None if from_b1 is not None else ResNet18_Weights[config["weights"]]
    model = resnet18(weights=weights)
    model.fc = nn.Sequential(nn.Dropout(config["dropout"]), nn.Linear(model.fc.in_features, 2))
    if from_b1 is not None:
        model.load_state_dict(from_b1)

    for name, module in model.named_children():
        module.requires_grad_(name in stage["trainable"] or stage["trainable"] == ["all"])
    head = list(model.fc.parameters())
    backbone = [
        parameter for name, parameter in model.named_parameters()
        if not name.startswith("fc.") and parameter.requires_grad
    ]
    groups = [{"params": head, "lr": stage["head_lr"]}]
    if backbone:
        groups.append({"params": backbone, "lr": stage["backbone_lr"]})
    return model, groups


def training_mode(model, stage):
    model.train()
    for name, module in model.named_children():
        if name not in stage["trainable"] and stage["trainable"] != ["all"]:
            module.eval()
