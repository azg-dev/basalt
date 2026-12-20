#!/usr/bin/env python3
"""Check the stopped-by-default lab template and the tagged Python config parser."""
import json
from pathlib import Path
import tempfile

import yaml
from serve.config_check import problems


def verify(path):
    ns, cm, deploy = list(yaml.safe_load_all(path.read_text()))
    assert [part['kind'] for part in (ns, cm, deploy)] == ['Namespace', 'ConfigMap', 'Deployment']
    assert cm['metadata']['namespace'] == deploy['metadata']['namespace'] == ns['metadata']['name']
    spec = deploy['spec']
    pod = spec['template']['spec']
    container, = pod['containers']
    assert spec['replicas'] == 0 and spec['strategy']['type'] == 'Recreate'
    assert 'hostNetwork' not in pod and not pod['automountServiceAccountToken']
    assert container['resources']['limits'] == {'nvidia.com/gpu': 1}
    assert container['imagePullPolicy'] == 'Never' and container['securityContext']['readOnlyRootFilesystem']
    mounts = {v['name']: v for v in container['volumeMounts']}
    assert all(mounts[v]['readOnly'] for v in ('models', 'config', 'auth'))
    text = cm['data']['basalt_config.json']
    doc = json.loads(text)
    assert doc['version'] == 2 and {m['alias'] for m in doc['models']} == {'glimmer', 'nano'}
    assert doc['server'] == {'host': '127.0.0.1', 'port': 8080, 'max-loaded-models': 1, 'lazy': True}
    for m in doc['models']:
        assert m['model'].startswith('/models/') and m['gpu'] == '0'
        assert m['max-running'] == 1 and m['max-context'] == 16384 and m['kv'] == 'int8' and m['spec'] == 0
        assert 'gpu-mode' not in m and 'vision' not in m
    with tempfile.TemporaryDirectory() as td:
        file = Path(td) / 'basalt_config.json'
        file.write_text(text)
        errors = problems(str(file))
        assert not errors, errors


if __name__ == '__main__':
    verify(Path(__file__).with_name('k3s.yaml'))
    print('Manifest invariants and Basalt v0.10.0 Python config parser passed (no engine or Kubernetes).')
