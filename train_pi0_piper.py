"""Train PiperX with official LeRobot PI0 and checked local pretrained weights."""
import contextlib
import io
import json
import sys
from pathlib import Path


def main():
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy
    from lerobot.scripts import lerobot_train as trainer

    contract = None
    if '--help' not in sys.argv and '-h' not in sys.argv:
        from tutorial_v3 import dataset_robot
        roots = [arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--dataset.root=')]
        if len(roots) != 1:
            raise ValueError('Provide --dataset.root=/absolute/path using the equals syntax.')
        root = Path(roots[0]).resolve()
        dataset_robot(root, robot='piper_x')
        contract = json.loads((root / 'integration.json').read_text())
        print(f'PIPERX_DATASET_VALIDATED {root}', flush=True)

    original_load = PI0Policy.from_pretrained.__func__

    @classmethod
    def checked_from_pretrained(cls, pretrained_name_or_path, **kwargs):
        weights = Path(pretrained_name_or_path) / 'model.safetensors'
        if not weights.is_file():
            raise FileNotFoundError(f'Local pretrained weights required: {weights}')
        capture = io.StringIO()
        kwargs['strict'] = True
        with contextlib.redirect_stdout(capture):
            model = original_load(cls, pretrained_name_or_path, **kwargs)
        messages = capture.getvalue()
        print(messages, end='', flush=True)
        if 'All keys loaded successfully!' not in messages:
            raise RuntimeError('PI0 pretrained weights did not load completely; refusing to train.')
        count = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'PI0_VERIFIED_WEIGHTS total_parameters={count} trainable_parameters={trainable}', flush=True)
        return model

    original_save = trainer.save_checkpoint

    def save_piper_checkpoint(checkpoint_dir, *args, **kwargs):
        original_save(checkpoint_dir, *args, **kwargs)
        if contract is not None:
            dest = Path(checkpoint_dir) / 'pretrained_model' / 'integration.json'
            dest.write_text(json.dumps(contract, indent=2))

    PI0Policy.from_pretrained = checked_from_pretrained
    trainer.save_checkpoint = save_piper_checkpoint
    trainer.main()


if __name__ == '__main__':
    main()
