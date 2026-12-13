"""Train a supervised image adapter against frozen CLIP text prototypes."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from data_loader import create_dataloaders
from metrics import evaluate, save_json, summarize
from utils import get_device, set_seed


def clip_preprocess():
    return transforms.Compose([
        transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.48145466, 0.4578275, 0.40821073),
            (0.26862954, 0.26130258, 0.27577711),
        ),
    ])

def read_guideline(path, class_names):
    sections = path.read_text(encoding="utf-8").strip().split("\n\n")
    descriptions = {}
    for section in sections[1:]:
        label, _, description = section.partition("\n")
        if label.casefold() in descriptions or not description.strip():
            raise ValueError(f"Duplicate label or empty guideline entry: {label}")
        descriptions[label.casefold()] = description.strip()
    missing = [name for name in class_names if name.casefold() not in descriptions]
    if missing:
        raise ValueError(f"Missing guideline entries: {', '.join(missing)}")
    return [descriptions[name.casefold()] for name in class_names]


class ImageAdapter(nn.Module):
    def __init__(self, prototypes, logit_scale):
        super().__init__()
        width = prototypes.shape[1]
        self.residual = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.residual.weight)
        self.register_buffer("prototypes", prototypes)
        self.register_buffer("logit_scale", logit_scale)

    def forward(self, images):
        adapted = F.normalize(images + self.residual(images), dim=-1)
        return self.logit_scale * (adapted @ self.prototypes.T)


@torch.no_grad()
def encode_images(clip, loader, device):
    features, labels = [], []
    for pixels, targets in loader:
        pooled = clip.vision_model(pixel_values=pixels.to(device)).pooler_output
        features.append(F.normalize(clip.visual_projection(pooled), dim=-1).cpu())
        labels.append(targets)
    return TensorDataset(torch.cat(features), torch.cat(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("CatEmotions"))
    parser.add_argument("--guideline", type=Path, default=Path("guideline.txt"))
    parser.add_argument("--text", choices=("guideline", "names"), default="guideline")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32",
                        help="Hugging Face CLIP model ID or local model directory")
    parser.add_argument("--output", type=Path, default=Path("results/clip"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or args.lr <= 0:
        parser.error("Batch size, epochs and learning rate must be positive.")

    set_seed(args.seed)
    device = get_device(args.device)
    preprocess = clip_preprocess()
    train_images, valid_images, class_names = create_dataloaders(
        str(args.data), num_workers=0, batch_size=args.batch_size,
        transform=preprocess, shuffle_train=False,
    )
    descriptions = (
        read_guideline(args.guideline, class_names) if args.text == "guideline"
        else [f"A photo of a {name.lower()} cat." for name in class_names]
    )

    from transformers import CLIPModel, CLIPTokenizerFast

    clip = CLIPModel.from_pretrained(args.model).to(device).eval()
    clip.requires_grad_(False)
    if clip.config.vision_config.image_size != 224:
        parser.error("--model must use 224-pixel CLIP inputs.")
    tokenizer = CLIPTokenizerFast.from_pretrained(args.model)
    tokens = tokenizer(descriptions, padding=True, return_tensors="pt").to(device)
    if tokens.input_ids.shape[1] > clip.config.text_config.max_position_embeddings:
        parser.error("A class description exceeds the CLIP text context. Shorten it before training.")
    with torch.no_grad():
        pooled = clip.text_model(**tokens).pooler_output
        prototypes = F.normalize(clip.text_projection(pooled), dim=-1)
        adapter = ImageAdapter(prototypes, clip.logit_scale.exp()).to(device)

    print(f"Device: {device} | Text: {args.text} | Classes: {class_names}", flush=True)
    print("Encoding training and validation images with frozen CLIP.", flush=True)
    train_features = encode_images(clip, train_images, device)
    valid_features = encode_images(clip, valid_images, device)
    del clip
    train_loader = DataLoader(train_features, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_features, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_epoch, best_metrics, best_state = 0, None, None

    for epoch in range(1, args.epochs + 1):
        adapter.train()
        train_loss = 0.0
        for embeddings, labels in train_loader:
            optimizer.zero_grad()
            logits = adapter(embeddings.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)

        metrics = evaluate(adapter, valid_loader, criterion, device)
        train_loss /= len(train_features)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": metrics["loss"], "val_acc": metrics["accuracy"]})
        print(f"Epoch {epoch:02d} | Train loss {train_loss:.4f} | Val acc {metrics['accuracy']:.1%}", flush=True)
        if best_metrics is None or metrics["accuracy"] > best_metrics["accuracy"]:
            best_epoch, best_metrics = epoch, metrics
            best_state = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}

    result = summarize(best_metrics["labels"], best_metrics["predictions"], class_names, "CLIP validation")
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / f"clip_{args.text}_seed{args.seed}"
    metadata = {"model_id": args.model, "class_names": class_names, "descriptions": descriptions,
                "text": args.text, "seed": args.seed, "best_epoch": best_epoch}
    torch.save({**metadata, "adapter_state_dict": best_state}, stem.with_suffix(".pth"))
    save_json(stem.with_suffix(".json"), {**metadata, **result, "history": history})
    print(f"Saved {stem}.pth and {stem}.json")


if __name__ == "__main__":
    main()
