"""Print the facts needed to choose a Legal-BERT configuration.  Run: python -m backend.models.env_check"""
import platform
import sys


def main() -> None:
    print("python      :", sys.version.split()[0], platform.platform())
    try:
        import torch
        print("torch       :", torch.__version__)
        print("cuda avail. :", torch.cuda.is_available())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print("gpu         :", p.name, f"{p.total_memory / 1e9:.1f} GB")
    except ImportError:
        print("torch       : NOT INSTALLED")
    for pkg in ("transformers", "sentence_transformers", "sklearn", "pandas"):
        try:
            print(f"{pkg:12}:", __import__(pkg).__version__)
        except ImportError:
            print(f"{pkg:12}: NOT INSTALLED")


if __name__ == "__main__":
    main()
