"""Run the notebook with 32 training images and one epoch."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch
from torch.utils.data import DataLoader


def smoke_check(device):
    root = Path(__file__).resolve().parent
    notebook = json.loads((root / "GPThw5.ipynb").read_text())
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
    source = "\n\n".join(cells.values())
    compile(source, "GPThw5.ipynb", "exec")
    assert len(source.splitlines()) <= 800
    torch.set_num_threads(2)
    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="hw5-smoke-", dir="/tmp/opencode") as folder:
        temporary = Path(folder)
        (temporary / "hw5").mkdir()
        (temporary / "hw4").mkdir()
        (temporary / "hw4/data").symlink_to(root.parent / "hw4/data", target_is_directory=True)
        shutil.copy(root / "test.png", temporary / "hw5/test.png")
        try:
            os.chdir(temporary)
            namespace = {}
            for name in ("imports", "data-and-settings", "transformer-model", "display-and-psnr"):
                exec(cells[name], namespace)
            data_dir = namespace["data_dir"]
            os.chdir(temporary / "hw5")
            exec(cells["data-and-settings"], namespace)
            assert namespace["data_dir"] == data_dir
            data = namespace["train_data"]
            assert len(data) == 60000 and "test_data" not in namespace
            data.data, data.targets = data.data[:32], data.targets[:32]
            namespace.update(device=torch.device(device), Train_Epochs=1, display=lambda image: None,
                             train_dataloader=DataLoader(data, batch_size=16, shuffle=False))
            exec(cells["training"], namespace)
            model = namespace["model"]
            assert not any(isinstance(layer, torch.nn.modules.conv._ConvNd) for layer in model.modules())
            for size in (28, 32):
                images = torch.rand(2, 1, size, size, device=device)
                tokens = namespace["patchify"](images, 4)
                torch.testing.assert_close(namespace["unpatchify"](tokens, size, size, 4), images)
                model.zero_grad(set_to_none=True)
                result = model(images)
                assert result.shape == images.shape and torch.isfinite(result).all()
                torch.nn.functional.l1_loss(result, images).backward()
                gradient = model.blocks[0].attn.qkv.weight.grad
                assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
            clean = torch.zeros(2, 1, 28, 28)
            torch.testing.assert_close(namespace["psnr_per_image"](clean + 0.1, clean), torch.full((2,), 20.0))
            assert torch.isinf(namespace["psnr_per_image"](clean, clean)).all()
            inputs = []
            hook = model.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach().cpu()))
            exec(cells["training-first-ten"], namespace)
            exec(cells["external-image"], namespace)
            hook.remove()
            assert [tuple(image.shape) for image in inputs] == [(10, 1, 28, 28), (1, 1, 32, 32)]
            assert all(image.min() < 0 and image.max() > 1 for image in inputs)
            torch.testing.assert_close(namespace["first_images"], data.data[:10].unsqueeze(1).float() / 255)
            assert namespace["first_labels"] == [f"#{index}: {data.targets[index].item()}" for index in range(10)]
            outputs = sorted(path.name for path in namespace["output_dir"].iterdir())
            assert outputs == ["01_training_first_10.png", "02_test_png.png"]
            for path in namespace["output_dir"].iterdir():
                with namespace["Image"].open(path) as image:
                    assert image.height == 304 and image.getextrema() != ((255, 255),) * 3
            print(f"PASS {device}: {len(source.splitlines())} lines, L1 training, both sizes, gradients, PSNR and task images")
        finally:
            os.chdir(original_cwd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    smoke_check(parser.parse_args().device)
