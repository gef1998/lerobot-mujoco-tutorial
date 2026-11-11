"""Copy the bundled v2.1 example and convert only the copy to v3.0."""
import argparse
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=Path('demo_data_example'))
    p.add_argument('--output', type=Path, default=Path('demo_data_example_v3'))
    a = p.parse_args()
    if a.output.exists() or a.output.with_name(a.output.name + '_old').exists() or a.output.with_name(a.output.name + '_v30').exists():
        raise FileExistsError('Output or converter temporary/backup path already exists; choose a new output.')
    shutil.copytree(a.source.resolve(), a.output.resolve())
    from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset
    convert_dataset(repo_id='local/omy_pnp', root=a.output.resolve(), push_to_hub=False)
    from tutorial_v3 import require_v3
    print('Converted:', require_v3(a.output))


if __name__ == '__main__':
    main()
