"""Smoke-test notebook cells with 32 MNIST images and one training epoch."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile

import matplotlib
import torch
from torchvision import datasets, transforms


def smoke_check(device):
    matplotlib.use("Agg")
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    cells = json.loads((root / "Myhw4_conv.ipynb").read_text())["cells"]
    namespace = {}
    exec("".join(cells[0]["source"]), namespace)
    namespace["display"] = lambda *args: None
    data = datasets.MNIST(root / "data", train=True, download=False,
                          transform=transforms.ToTensor())
    data.data, data.targets = data.data[:32], data.targets[:32]

    with tempfile.TemporaryDirectory(prefix="hw4-smoke-", dir="/tmp/opencode") as temporary:
        output = Path(temporary) / "vqvae_output"
        output.mkdir()
        torch.manual_seed(42)
        namespace.update(
            train_data=data, device=torch.device(device), output_dir=output,
            Train_Epochs=1,
            train_dataloader=torch.utils.data.DataLoader(
                data, batch_size=16, shuffle=True,
                generator=torch.Generator().manual_seed(42),
            ),
        )
        for cell in cells[2:]:
            if cell["cell_type"] != "code":
                continue
            compare = namespace.get("compare_quantization")
            if cell["id"] == "conv-tf-experiments":
                # Model a running kernel whose helper still has three parameters.
                def legacy_compare(model, image, destination):
                    return compare(model, image, destination)

                namespace["compare_quantization"] = legacy_compare
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
            if cell["id"] == "conv-tf-experiments":
                namespace["compare_quantization"] = compare
                assert list(namespace["tf_quantization_results"]) == [
                    "Top score", "2nd score", "Random",
                ]
            print(f"PASS {device}: {cell['id']}")

        net = namespace["tf_model"]
        assert not hasattr(net, "position")
        assert not hasattr(net, "temperature")
        assert isinstance(net.selector[0], torch.nn.TransformerEncoderLayer)
        assert net.selector[0].self_attn.num_heads == 1
        assert torch.isfinite(net.selector[-1].weight.grad).all()
        assert net.selector[-1].weight.grad.abs().sum() > 0
        net.eval()
        images = namespace["first_images"][:2]
        with torch.no_grad():
            torch.testing.assert_close(net(images)[0], net(images)[0])
            encoded = net.encode(images)
            quantized, codes = net.quantize(encoded)
            torch.testing.assert_close(net(images)[0], net.decode(quantized), atol=2e-5, rtol=1e-4)
            assert torch.equal(net(images)[-1], codes)
        net.train()
        _, _, reconstruction, codebook, commitment, _ = net(images)
        net.zero_grad(set_to_none=True)
        reconstruction.backward(retain_graph=True)
        assert net.selector[0].self_attn.in_proj_weight.grad.abs().sum() > 0
        assert net.selector[-1].weight.grad.abs().sum() > 0
        assert net.encoder[0].weight.grad.abs().sum() > 0
        assert net.codebook.weight.grad is None
        net.zero_grad(set_to_none=True)
        codebook.backward(retain_graph=True)
        assert net.codebook.weight.grad.abs().sum() > 0
        assert net.encoder[0].weight.grad is None and net.selector[-1].weight.grad is None
        net.zero_grad(set_to_none=True)
        commitment.backward()
        assert net.encoder[0].weight.grad.abs().sum() > 0
        assert net.codebook.weight.grad is None
        for directory in (output, namespace["tf_output_dir"]):
            for name in ("01_digits_0_to_9.png", "02_noisy_five.png",
                         "03_quantization_comparison.png", "04_code_usage_and_pca.png",
                         "04_code_usage_and_pca.pdf", "code_statistics.json"):
                assert (directory / name).stat().st_size > 0, name
        stats = json.loads((Path(temporary) / "vqvae_conv_simple_codebook_comparison.json").read_text())
        assert len(stats["test_indices"]) == 256
        for model in stats["models"]:
            assert sum(model["counts"]) == 256 * 49
        print(f"PASS {device}: legacy signature, selector gradients, deterministic evaluation and exports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    smoke_check(parser.parse_args().device)
