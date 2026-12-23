"""Step 0: download the network weights and the EDS scenes from our Hugging Face repo.

NEEDS
  Access to the private repo named in config/project.yaml (huggingface_repo): ask the team
  to add you to the organization. Then log in once on your computer:
    python -c "from huggingface_hub import login; login()"
  Never write your access token in a file of this project.

GIVES
  checkpoints/                    the network weights
  <dataset_root>/<scene folder>/  the unpacked scenes (dataset_root: config/project.yaml)
Neither is stored in Git. Files and scenes that are already there are not replaced.

EXAMPLES (from the project folder)
  python scripts/download_data.py                            weights and 01_peanuts_light
  python scripts/download_data.py --scenes 00_peanuts_dark 08_peanuts_running

OPTIONS
  --scenes   scenes to download (default: 01_peanuts_light). Available: 00_peanuts_dark
             (1.0 GB), 01_peanuts_light (1.8 GB), 02_rocket_earth_light (2.7 GB),
             03_rocket_earth_dark (3.0 GB) and 08_peanuts_running (5.1 GB). While
             unpacking, a scene needs a bit more than twice this space.

The scenes are unchanged copies of the public EDS dataset: https://rpg.ifi.uzh.ch/eds.html
"""
import argparse, sys, tarfile, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reloc.config import inside, read_yaml, safe_name


def download_weights(repo):
    from huggingface_hub import snapshot_download
    snapshot_download(repo, repo_type='dataset', allow_patterns='checkpoints/*', local_dir=ROOT)
    print('Weights ready:', ROOT / 'checkpoints')


def download_scene(repo, scene, dataset_root):
    from huggingface_hub import hf_hub_download
    # The scene settings decide the folder name; a scene without settings uses its own name.
    settings = ROOT / 'config/scenes' / f'{safe_name(scene)}.yaml'
    folder = inside(dataset_root, read_yaml(settings)['dataset_dir'] if settings.exists() else scene)
    if folder.exists():
        print('Already there:', folder)
        return
    dataset_root.mkdir(parents=True, exist_ok=True)
    # Unpack in a temporary folder, so an interrupted run never leaves half a scene behind.
    with tempfile.TemporaryDirectory(dir=dataset_root) as temporary:
        archive = hf_hub_download(repo, f'scenes/{scene}.tgz', repo_type='dataset', local_dir=temporary)
        unpacked = Path(temporary) / 'unpacked'
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter='data')
        unpacked.rename(folder)
    print('Scene ready:', folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download the weights and EDS scenes')
    parser.add_argument('--scenes', nargs='+', default=['01_peanuts_light'])
    arguments = parser.parse_args()
    project = read_yaml(ROOT / 'config/project.yaml')
    download_weights(project['huggingface_repo'])
    for scene in arguments.scenes:
        download_scene(project['huggingface_repo'], scene, (ROOT / project['dataset_root']).resolve())
