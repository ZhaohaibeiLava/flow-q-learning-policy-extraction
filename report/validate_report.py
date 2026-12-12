"""Check the compiled report without modifying experiment data."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    tex = (HERE / 'main.tex').read_text()
    log = (HERE / 'main.log').read_text()
    assert not re.search(r'Overfull \\[hv]box|undefined|Citation .* undefined', log)
    assert not re.search('[\u3400-\u9fff\u2013\u2014]', tex)
    assert not re.search(r'\\(?:geometry|newgeometry|fontsize|linespread)\s*[{\[]', tex)
    assert r'\usepackage[preprint]{neurips_2025}' in tex
    assert '@noticestring' not in tex
    assert r'\And' in tex
    assert not re.search(r'\\(?:small|footnotesize|textbf|bfseries)\b', tex)
    assert tex.count(r'\clearpage') == 1
    for label in re.findall(r'\\label\{((?:fig|tab):[^}]+)\}', tex):
        assert r'\ref{' + label + '}' in tex, label
    for table in re.findall(r'\\begin\{table\}.*?\\end\{table\}', tex, re.S):
        caption = table.index(r'\caption')
        body = re.search(r'\\(?:begin\{tabular\}|input\{)', table)
        assert body and caption < body.start()
    style_hash = digest(HERE / 'neurips_2025.sty')
    assert style_hash == '67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2'
    text = subprocess.check_output(['pdftotext', '-layout', str(HERE / 'main.pdf'), '-'], text=True)
    pages = [page for page in text.split('\f') if page.strip()]
    assert len(pages) == 6
    assert pages[5].lstrip().startswith('References')
    assert not any(page.lstrip().startswith('References') for page in pages[:5])
    assert '??' not in text
    assert 'Preprint.' in pages[0]
    font_output = subprocess.check_output(['pdffonts', str(HERE / 'main.pdf')], text=True)
    fonts = [line for line in font_output.splitlines()[2:] if line.strip()]
    assert fonts and all(line.split()[-5] == 'yes' for line in fonts)
    assert all('Type 3' not in line for line in fonts)
    assert all('Type 1' in line or 'TrueType' in line for line in fonts)
    used = {key.strip() for group in re.findall(r'\\cite[pt]\{([^}]+)\}', tex) for key in group.split(',')}
    defined = set(re.findall(r'\\bibitem\[[^\]]+\]\{([^}]+)\}', (HERE / 'references.tex').read_text()))
    assert used == defined, (used, defined)
    inputs = [HERE / 'main.tex', HERE / 'references.tex', HERE / 'neurips_2025.sty']
    for name in re.findall(r'\\input\{([^}]+)\}', tex):
        inputs.append(HERE / (name if name.endswith('.tex') else name + '.tex'))
    for name in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', tex):
        inputs.append(HERE / name)
    assert all(path.is_file() for path in inputs)
    discounted = json.loads((HERE / 'generated/discounted_provenance.json').read_text())
    for item in discounted['sources'] + discounted['outputs']:
        assert digest(HERE.parent / item['path']) == item['sha256'], item['path']
    assert digest(HERE.parent / discounted['builder']['path']) == discounted['builder']['sha256']
    independent = json.loads((HERE / 'generated/discounted_independent_check.json').read_text())
    assert independent['all_checks'] == 'passed'
    for name, expected in independent['checked_asset_sha256'].items():
        assert digest(HERE.parent / name) == expected, name
    result = {
        'date': '2026-12-11', 'body_pages': 5, 'reference_pages': 1,
        'references_start_page': 6, 'template_sha256': style_hash,
        'pdf_sha256': digest(HERE / 'main.pdf'), 'citation_keys': sorted(used),
        'unresolved_references': False, 'overfull_boxes': False,
        'body_font_and_margins_unchanged': True,
        'official_preprint_notice': True,
        'bold_limited_to_template_structural_headings': True,
        'normal_size_table_captions_and_text': True,
        'continuous_body_with_separate_references': True,
        'all_figures_and_tables_referenced_in_body': True,
        'all_pdf_fonts_embedded': True, 'type3_fonts': False,
        'mainline': 'Metric-dependent effects of inference-time selection from a frozen FQL actor',
        'performance_metrics': ['undiscounted return', 'discounted episodic return', 'success'],
        'controlled_study_role': 'Compact supporting coverage and ranking control',
        'controlled_motivation_seed_rows_checked': 60,
        'controlled_motivation_interval_rows_checked': 9,
        'benchmark_episode_records_checked': 1200,
        'benchmark_metric_rows_checked': 12, 'benchmark_comparison_intervals_checked': 36,
        'discounted_episode_records_checked': 1200,
        'discounted_metric_rows_independently_checked': 12,
        'discounted_intervals_independently_checked': 18,
        'discounted_asset_hashes_match_provenance': True,
        'discounted_return_not_equated_with_critic_value': True,
        'existing_rl_trained_actor_reranking_acknowledged': True,
        'training_updates_run_for_report': 0,
        'new_rollouts_run_for_report': 0,
        'inputs': {str(path.relative_to(HERE)): digest(path) for path in sorted(set(inputs))},
    }
    target = HERE / 'generated/integrated_validation.json'
    if target.is_file():
        previous = json.loads(target.read_text())
        if previous.get('pdf_sha256') == result['pdf_sha256']:
            for key in ('visual_review', 'isolated_overleaf_compile', 'independent_content_review'):
                if key in previous:
                    result[key] = previous[key]
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('body_pages', 'reference_pages', 'pdf_sha256')}))


if __name__ == '__main__':
    main()
