"""Export the Hybrid FQL report and a self-contained Overleaf bundle."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FILES = (
    'main.tex', 'references.tex', 'neurips_2025.sty', 'README.md',
    'generated/benchmark_macros.tex',
    'generated/benchmark_provenance.json',
    'generated/discounted_macros.tex', 'generated/metric_table.tex',
    'generated/discounted_metrics.csv', 'generated/discounted_intervals.csv',
    'generated/discounted_provenance.json',
    'generated/discounted_independent_check.json',
    'generated/motivation_macros.tex', 'generated/motivation_table.tex',
    'generated/motivation_provenance.json', 'generated/hybrid_schematic_provenance.json',
    'generated/reference_verification.json', 'generated/integrated_validation.json',
    'generated/neurips_format_review.json',
    'figures/hybrid_schematic.pdf', 'figures/benchmark_metrics.pdf',
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    pdf = HERE / 'main.pdf'
    if not pdf.is_file():
        raise SystemExit('Compile report/main.tex before exporting.')
    missing = [name for name in FILES if not (HERE / name).is_file()]
    if missing:
        raise SystemExit(f'Missing compilation or validation files: {missing}')
    output = ROOT / 'output'
    (output / 'pdf').mkdir(parents=True, exist_ok=True)
    target = output / 'pdf/Stats219_Final_Report.pdf'
    shutil.copy2(pdf, target)
    archive = output / 'Stats219_Final_Report_Overleaf.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in FILES:
            bundle.write(HERE / name, name)
    manifest = {
        'pdf_sha256': digest(target),
        'overleaf_sha256': digest(archive),
        'files': [{'path': name, 'sha256': digest(HERE / name)} for name in FILES],
    }
    (output / 'Stats219_Final_Report_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'pdf': str(target), 'overleaf': str(archive), 'files': len(FILES)}))


if __name__ == '__main__':
    main()
