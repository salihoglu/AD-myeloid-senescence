"""Export full source-derived review endpoints without significance filtering."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    'seaad_designated_MTG_primary.csv',
    'seaad_MTG_microPVM3_posthoc_focused.csv',
    'seaad_MTG_microPVM3_posthoc_sensitivity.csv',
    'seaad_MTG_microPVM3_posthoc_LOO.csv',
    'GSE254205_external_M3_transfer_audit.json',
    'M3_discovery_validation_audit.json',
    'GSE260461_gate_capture_source_bias.csv',
]


def main():
    result = {}
    for name in SOURCES:
        path = ROOT / 'results' / name
        if not path.is_file():
            raise FileNotFoundError(f'Required review endpoint missing: {name}')
        contents = (json.loads(pd.read_csv(path).to_json(orient='records'))
                    if path.suffix == '.csv' else json.loads(path.read_text()))
        result[name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'contents': contents}
    scores = pd.read_csv(ROOT / 'results/seaad_donor_region_signature_scores.csv')
    if scores.duplicated(['donor', 'region', 'signature']).any():
        raise ValueError('Duplicate exported score keys; regenerate with current code')
    target = ROOT / 'review_outputs'
    target.mkdir(exist_ok=True)
    (target / 'review_endpoints.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
