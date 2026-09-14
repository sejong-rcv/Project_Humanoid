#!/usr/bin/env python3
"""Resolve and materialize an immutable Hugging Face dataset snapshot."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlparse

_REPO_PART=re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
_SHA=re.compile(r'^[0-9a-fA-F]{40,64}$')

class DatasetInputError(ValueError): pass


def normalize_dataset_id(value:str)->str:
    if not isinstance(value,str) or not value.strip():raise DatasetInputError('dataset must be owner/name or a Hugging Face dataset URL')
    value=value.strip()
    if '://' in value:
        parsed=urlparse(value)
        if parsed.scheme not in ('http','https') or parsed.netloc.lower() not in ('huggingface.co','www.huggingface.co'):
            raise DatasetInputError('dataset URL must use huggingface.co')
        parts=[part for part in parsed.path.split('/') if part]
        if len(parts)!=3 or parts[0]!='datasets':raise DatasetInputError('dataset URL must be https://huggingface.co/datasets/owner/name')
        owner,name=parts[1:]
    else:
        parts=value.split('/')
        if len(parts)!=2:raise DatasetInputError('dataset ID must be owner/name')
        owner,name=parts
    if name.endswith('.git'):name=name[:-4]
    if not all(_REPO_PART.fullmatch(part or '') for part in (owner,name)):
        raise DatasetInputError('dataset owner and name may contain letters, numbers, dot, underscore, and hyphen')
    return f'{owner}/{name}'


def _write_metadata(output:Path,metadata:dict)->None:
    with (output/'metadata.json').open('x',encoding='utf-8') as stream:
        json.dump(metadata,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def materialize_dataset(dataset,revision,output,local_dataset=None,api=None,snapshot_download_fn=None):
    output=Path(output).expanduser()
    local_source=Path(local_dataset).expanduser().resolve() if local_dataset is not None else None
    local_source_exists=bool(local_source and local_source.is_dir())
    output.mkdir(parents=True,exist_ok=False)
    metadata={'status':'FAILED','requested_revision':revision,
              'repo_type':'dataset','output_dir':str(output.resolve()),'executes_dataset_code':False}
    try:
        repo_id=normalize_dataset_id(dataset);metadata['repo_id']=repo_id
        if not isinstance(revision,str) or not revision.strip():raise DatasetInputError('revision must be a non-empty string')
        if local_dataset is not None:
            source=local_source
            if not local_source_exists:raise DatasetInputError(f'local dataset snapshot is not an existing directory: {source}')
            metadata.update(status='DONE',source='local_existing_snapshot',remote_provenance=False,
                            resolved_sha=None,snapshot_path=str(source))
        else:
            if api is None or snapshot_download_fn is None:
                try:
                    from huggingface_hub import HfApi,snapshot_download
                except ImportError as exc:
                    raise RuntimeError('huggingface_hub is required for remote dataset snapshots') from exc
                api=api or HfApi();snapshot_download_fn=snapshot_download_fn or snapshot_download
            info=api.dataset_info(repo_id=repo_id,revision=revision.strip())
            resolved=getattr(info,'sha',None)
            if not isinstance(resolved,str) or not _SHA.fullmatch(resolved):
                raise RuntimeError('Hugging Face dataset_info did not return an immutable commit SHA')
            snapshot=output/'snapshot'
            downloaded=Path(snapshot_download_fn(repo_id=repo_id,repo_type='dataset',revision=resolved,
                                                   local_dir=str(snapshot))).resolve()
            if not downloaded.is_dir():raise RuntimeError(f'snapshot download did not produce a directory: {downloaded}')
            if downloaded!=snapshot.resolve():raise RuntimeError(f'snapshot download returned outside the requested local directory: {downloaded}')
            metadata.update(status='DONE',source='huggingface_snapshot',remote_provenance=True,
                            resolved_sha=resolved,snapshot_path=str(downloaded))
        _write_metadata(output,metadata);return metadata
    except Exception as exc:
        metadata.update(error={'type':type(exc).__name__,'message':str(exc)})
        try:_write_metadata(output,metadata)
        except FileExistsError:pass
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',help='owner/name or https://huggingface.co/datasets/owner/name')
    parser.add_argument('--revision',default='main',help='branch, tag, or commit to resolve and pin (default: main)')
    parser.add_argument('--output',type=Path,required=True,help='new caller-owned run directory')
    parser.add_argument('--local-dataset',type=Path,help='existing local snapshot for offline testing; no remote provenance claim')
    args=parser.parse_args(argv)
    try:
        metadata=materialize_dataset(args.dataset,args.revision,args.output,args.local_dataset)
        print(json.dumps(metadata,ensure_ascii=False,allow_nan=False));return 0
    except Exception as exc:
        error={'status':'FAILED','error':{'type':type(exc).__name__,'message':str(exc)},'output_dir':str(args.output)}
        print(json.dumps(error,ensure_ascii=False,allow_nan=False),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
