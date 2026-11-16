"""IGRIS operator console: preview/monitor plus explicitly armed hoist trials."""
import sys
import argparse
import json
from pathlib import Path


def configured_args(argv):
    """Resolve portable paths relative to the settings file, never enable motion."""
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config',type=Path)
    known,remaining=parser.parse_known_args(argv)
    options=['--operator-panel','--port','8123']
    if known.config:
        path=known.config.resolve()
        settings=json.loads(path.read_text())
        path_keys={'ready','core_profile','dds_xml','operator_log_dir'}
        if not isinstance(settings,dict) or set(settings)-path_keys-{'port'}:
            raise ValueError('operator config accepts port and file paths only; real authority is a CLI flag')
        for key,value in settings.items():
            if key=='port':
                if type(value) is not int or not 1<=value<=65535:raise ValueError('invalid operator port')
            else:
                if not isinstance(value,str) or not value:raise ValueError('invalid config path: '+key)
                value=str((path.parent/value).resolve())
                if key!='operator_log_dir' and not Path(value).is_file():raise FileNotFoundError(value)
            options.extend(['--'+key.replace('_','-'),str(value)])
    return [*options,*remaining]


def main(argv=None):
    from .workflow_preview import main as run
    run(configured_args(sys.argv[1:] if argv is None else argv))


if __name__=='__main__':main()
