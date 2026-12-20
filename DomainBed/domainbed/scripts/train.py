# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import argparse
import collections
import json
import os
import random
import sys
import time
import uuid
import hashlib

import numpy as np
import PIL
import torch
import torchvision
import torch.utils.data

from domainbed import datasets
from domainbed import hparams_registry
from domainbed import algorithms
from domainbed.lib import misc
from domainbed.lib import splits
from domainbed.lib.fast_data_loader import InfiniteDataLoader, FastDataLoader

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Domain generalization')
    parser.add_argument('--data_dir', type=str)
    parser.add_argument('--dataset', type=str, default="RotatedMNIST")
    parser.add_argument('--algorithm', type=str, default="ERM")
    parser.add_argument('--task', type=str, default="domain_generalization",
        choices=["domain_generalization", "domain_adaptation"])
    parser.add_argument('--hparams', type=str,
        help='JSON-serialized hparams dict')
    parser.add_argument('--hparams_seed', type=int, default=0,
        help='Seed for random hparams (0 means "default hparams")')
    parser.add_argument('--trial_seed', type=int, default=0,
        help='Trial number (used for seeding split_dataset and '
        'random_hparams).')
    parser.add_argument('--seed', type=int, default=0,
        help='Seed for everything else')
    parser.add_argument('--steps', type=int, default=None,
        help='Number of steps. Default is dataset-dependent.')
    parser.add_argument('--checkpoint_freq', type=int, default=None,
        help='Checkpoint every N steps. Default is dataset-dependent.')
    parser.add_argument('--test_envs', type=int, nargs='+', default=[0])
    parser.add_argument('--output_dir', type=str, default="train_output")
    parser.add_argument('--holdout_fraction', type=float, default=0.2)
    parser.add_argument('--uda_holdout_fraction', type=float, default=0,
        help="For domain adaptation, % of test to use unlabeled for training.")
    parser.add_argument('--skip_model_save', action='store_true')
    parser.add_argument('--save_model_every_checkpoint', action='store_true')
    parser.add_argument('--split_file', type=str, default=None,
        help='Optional shared split spec JSON (domainbed.lib.splits)')
    parser.add_argument('--tactile_encoder_ckpt', type=str, default=None,
        help='Optional frozen component encoder checkpoint dir/index')
    args = parser.parse_args()

    # If we ever want to implement checkpointing, just persist these values
    # every once in a while, and then load them from disk here.
    start_step = 0
    algorithm_dict = None

    os.makedirs(args.output_dir, exist_ok=True)
    sys.stdout = misc.Tee(os.path.join(args.output_dir, 'out.txt'))
    sys.stderr = misc.Tee(os.path.join(args.output_dir, 'err.txt'))

    print("Environment:")
    print("\tPython: {}".format(sys.version.split(" ")[0]))
    print("\tPyTorch: {}".format(torch.__version__))
    print("\tTorchvision: {}".format(torchvision.__version__))
    print("\tCUDA: {}".format(torch.version.cuda))
    print("\tCUDNN: {}".format(torch.backends.cudnn.version()))
    print("\tNumPy: {}".format(np.__version__))
    print("\tPIL: {}".format(PIL.__version__))

    print('Args:')
    for k, v in sorted(vars(args).items()):
        print('\t{}: {}'.format(k, v))

    if args.hparams_seed == 0:
        hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)
    else:
        hparams = hparams_registry.random_hparams(args.algorithm, args.dataset,
            misc.seed_hash(args.hparams_seed, args.trial_seed))
    if args.hparams:
        hparams.update(json.loads(args.hparams))

    print('HParams:')
    for k, v in sorted(hparams.items()):
        print('\t{}: {}'.format(k, v))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if args.dataset in vars(datasets):
        dataset = vars(datasets)[args.dataset](args.data_dir,
            args.test_envs, hparams)
    else:
        raise NotImplementedError

    # Component-cache datasets expose manifest-derived branch specs; inject
    # into hparams so Featurizer can unpack/fuse and optionally load frozen
    # encoders.  Non-component datasets are unaffected.
    if hasattr(dataset, "component_specs"):
        hparams["tactile_component_specs"] = dataset.component_specs
        if args.tactile_encoder_ckpt:
            hparams["tactile_encoder_ckpt"] = args.tactile_encoder_ckpt
        print('Component hparams:')
        for k in sorted(k for k in hparams
                        if k.startswith("tactile_component")
                        or k.startswith("tactile_encoder")
                        or k == "tactile_freeze_encoder"):
            v = hparams[k]
            if k == "tactile_component_specs":
                v = [c["component_id"] for c in v]
            print('\t{}: {}'.format(k, v))

    # Split each env into an 'in-split' and an 'out-split'. We'll train on
    # each in-split except the test envs, and evaluate on all splits.

    # To allow unsupervised domain adaptation experiments, we split each test
    # env into 'in-split', 'uda-split' and 'out-split'. The 'in-split' is used
    # by collect_results.py to compute classification accuracies.  The
    # 'out-split' is used by the Oracle model selectino method. The unlabeled
    # samples in 'uda-split' are passed to the algorithm at training time if
    # args.task == "domain_adaptation". If we are interested in comparing
    # domain generalization and domain adaptation results, then domain
    # generalization algorithms should create the same 'uda-splits', which will
    # be discared at training.
    in_splits = []
    out_splits = []
    uda_splits = []
    split_spec = None
    split_path = None
    loaded_split_file = None
    if args.split_file:
        split_spec = splits.load_split_spec(args.split_file)
        base_name = args.dataset.replace("Components", "")
        if split_spec.get("dataset") not in (args.dataset, base_name,
                                             base_name.replace("Session",
                                                              "Session")):
            raise ValueError(
                f"split_file dataset={split_spec.get('dataset')} does not "
                f"match --dataset {args.dataset}")
        if len(split_spec["envs"]) != len(dataset):
            raise ValueError(
                f"split_file has {len(split_spec['envs'])} envs but dataset "
                f"has {len(dataset)}")
        split_path = os.path.abspath(args.split_file)
        loaded_split_file = split_path

    recorded_in_local, recorded_out_local, recorded_uda_local = [], [], []
    env_sample_indices, env_names_record = [], []
    for env_i, env in enumerate(dataset):
        uda = []
        tactile_grouped = (
            getattr(env, "split_groups", None) is not None
            or hasattr(env, "sessions"))
        if split_spec is not None:
            es = split_spec["envs"][env_i]
            sample_indices = es["sample_indices"]
            in_keys = list(es["in_local"])
            out_keys = list(es["out_local"])
            uda_keys = []
            if env_i in args.test_envs and args.uda_holdout_fraction > 0 \
                    and es.get("uda_indices"):
                g2l = {int(g): k for k, g in enumerate(sample_indices)}
                uda_keys = [g2l[int(g)] for g in es["uda_indices"]
                            if int(g) in g2l]
                uda_set = set(es["uda_indices"])
                in_keys = [k for k in in_keys
                           if int(sample_indices[k]) not in uda_set]
            in_ = misc._SplitDataset(env, in_keys)
            out = misc._SplitDataset(env, out_keys)
            if uda_keys:
                uda = misc._SplitDataset(env, uda_keys)
            recorded_in_local.append([int(x) for x in in_keys])
            recorded_out_local.append([int(x) for x in out_keys])
            recorded_uda_local.append([int(x) for x in uda_keys])
            env_sample_indices.append([int(x) for x in sample_indices])
            env_names_record.append(es["env_name"])
        elif tactile_grouped:
            groups = getattr(env, "split_groups", None)
            if groups is None:
                groups = getattr(env, "sessions", None)
            out_keys, in_keys = splits.split_grouped_indices(
                groups, int(len(env) * args.holdout_fraction),
                misc.seed_hash(args.trial_seed, env_i))
            uda_keys = []
            if env_i in args.test_envs:
                sub_groups = (np.asarray(groups)[np.asarray(in_keys,
                                                             dtype=np.int64)]
                              if len(in_keys) else np.asarray([]))
                u_pos, i2_pos = splits.split_grouped_indices(
                    sub_groups,
                    int(len(in_keys) * args.uda_holdout_fraction),
                    misc.seed_hash(args.trial_seed, env_i))
                uda_keys = [in_keys[p] for p in u_pos]
                in_keys = [in_keys[p] for p in i2_pos]
            out = misc._SplitDataset(env, out_keys)
            in_ = misc._SplitDataset(env, in_keys)
            if uda_keys:
                uda = misc._SplitDataset(env, uda_keys)
            recorded_in_local.append([int(x) for x in in_keys])
            recorded_out_local.append([int(x) for x in out_keys])
            recorded_uda_local.append([int(x) for x in uda_keys])
            env_idx_map = list(range(len(env)))
            if hasattr(dataset, "_env_indices"):
                env_names_ds = getattr(dataset, "environments", [])
                if env_i < len(env_names_ds):
                    got = dataset._env_indices.get(env_names_ds[env_i])
                    if got is not None:
                        env_idx_map = [int(x) for x in got]
            env_sample_indices.append(env_idx_map)
            env_names_record.append(
                getattr(dataset, "environments", [str(env_i)])[env_i])
        else:
            out, in_ = misc.split_dataset(env,
                int(len(env) * args.holdout_fraction),
                misc.seed_hash(args.trial_seed, env_i))
            if env_i in args.test_envs:
                uda, in_ = misc.split_dataset(in_,
                    int(len(in_) * args.uda_holdout_fraction),
                    misc.seed_hash(args.trial_seed, env_i))

        if hparams['class_balanced']:
            in_weights = misc.make_weights_for_balanced_classes(in_)
            out_weights = misc.make_weights_for_balanced_classes(out)
            if uda is not None:
                uda_weights = misc.make_weights_for_balanced_classes(uda)
        else:
            in_weights, out_weights, uda_weights = None, None, None
        in_splits.append((in_, in_weights))
        out_splits.append((out, out_weights))
        if len(uda):
            uda_splits.append((uda, uda_weights))

    # Shared split spec persistence (tactile datasets): used by pretrain and
    # analysis entry points; classification protocol itself is unchanged.
    if split_spec is None and len(env_sample_indices) == len(dataset) \
            and getattr(dataset, "TactileBaseMarker", True) \
            and (args.dataset.startswith("Tactile") or
                 hasattr(dataset, "component_specs")):
        base_name = args.dataset.replace("Components", "")
        if base_name == "TactileSelfActionSession":
            protocol = "session_fold"
        elif base_name.startswith("Tactile"):
            protocol = "leave_one_subject_out"
        else:
            protocol = "grouped"
        split_spec = splits.make_spec_from_selections(
            base_name, env_sample_indices, env_names_record,
            recorded_in_local, recorded_out_local,
            protocol=protocol, trial_seed=args.trial_seed,
            holdout_fraction=args.holdout_fraction,
            uda_local=recorded_uda_local)
        split_path = os.path.join(args.output_dir, "split_spec.json")
        splits.save_split_spec(split_path, split_spec)

    if args.task == "domain_adaptation" and len(uda_splits) == 0:
        raise ValueError("Not enough unlabeled samples for domain adaptation.")

    train_loaders = [InfiniteDataLoader(
        dataset=env,
        weights=env_weights,
        batch_size=hparams['batch_size'],
        num_workers=dataset.N_WORKERS)
        for i, (env, env_weights) in enumerate(in_splits)
        if i not in args.test_envs]

    uda_loaders = [InfiniteDataLoader(
        dataset=env,
        weights=env_weights,
        batch_size=hparams['batch_size'],
        num_workers=dataset.N_WORKERS)
        for i, (env, env_weights) in enumerate(uda_splits)]

    eval_loaders = [FastDataLoader(
        dataset=env,
        batch_size=64,
        num_workers=dataset.N_WORKERS)
        for env, _ in (in_splits + out_splits + uda_splits)]
    eval_weights = [None for _, weights in (in_splits + out_splits + uda_splits)]
    eval_loader_names = ['env{}_in'.format(i)
        for i in range(len(in_splits))]
    eval_loader_names += ['env{}_out'.format(i)
        for i in range(len(out_splits))]
    eval_loader_names += ['env{}_uda'.format(i)
        for i in range(len(uda_splits))]

    algorithm_class = algorithms.get_algorithm_class(args.algorithm)
    algorithm = algorithm_class(dataset.input_shape, dataset.num_classes, len(dataset) - len(args.test_envs), hparams)

    if algorithm_dict is not None:
        algorithm.load_state_dict(algorithm_dict)

    algorithm.to(device)

    train_minibatches_iterator = zip(*train_loaders)
    uda_minibatches_iterator = zip(*uda_loaders)
    checkpoint_vals = collections.defaultdict(lambda: [])

    steps_per_epoch = min([len(env)/hparams['batch_size'] for env,_ in in_splits])

    n_steps = args.steps or dataset.N_STEPS
    checkpoint_freq = args.checkpoint_freq or dataset.CHECKPOINT_FREQ

    # --- run tracking metadata (does not alter protocol/algorithm) ---
    def _file_sha(path):
        if not path or not os.path.isfile(path):
            return None
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for blk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(blk)
        return h.hexdigest()

    ds_cfg = getattr(dataset, "config", {}) or {}
    ds_cfg_hash = hashlib.sha256(json.dumps(
        ds_cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    featurizer = getattr(algorithm, "featurizer", None)
    enc_sources = getattr(featurizer, "encoder_sources", None)
    enc_info = None
    if enc_sources is not None:
        enc_info = {
            "checkpoint_argument": args.tactile_encoder_ckpt,
            "frozen": bool(getattr(featurizer, "frozen", False)),
            "sources": enc_sources,
            "files_sha256": {
                cid: _file_sha(v.get("file"))
                for cid, v in enc_sources.items() if v.get("file")
            },
        }
    component_info = None
    if hasattr(dataset, "component_specs"):
        component_info = {
            "component_ids": [c["component_id"]
                              for c in dataset.component_specs],
            "branches": [{
                "component_id": c["component_id"],
                "offset": c.get("offset"), "shape": c["shape"],
                "output_config": c["output_config"], "kind": c["kind"],
                "unit": c["unit"], "physical_group": c["physical_group"],
                "operator_chain": c["operator_chain"],
                "is_transform": c.get("is_transform", False),
                "transform_name": c.get("transform_name"),
                "params": c.get("params", {}),
            } for c in dataset.component_specs],
            "cache_dir": getattr(getattr(dataset, "cache", None),
                                 "cache_dir", None),
            "fusion": hparams.get("tactile_component_fusion", "concat"),
            "latent_dim": hparams.get("tactile_component_latent_dim", 32),
        }
    tactile_tracking = {
        "dataset": args.dataset,
        "dataset_config": ds_cfg,
        "dataset_config_sha256": ds_cfg_hash,
        "input_shape": list(dataset.input_shape),
        "num_classes": int(dataset.num_classes),
        "environments": list(getattr(dataset, "environments", [])),
        "tactile_backbone": hparams.get("tactile_backbone"),
        "tactile_feature_dim": hparams.get("tactile_feature_dim"),
        "components": component_info,
        "encoder": enc_info,
        "split": {
            "file": split_path,
            "hash": split_spec["hash"] if split_spec else None,
            "protocol": split_spec["protocol"] if split_spec else None,
            "loaded_from": loaded_split_file,
            "trial_seed": args.trial_seed,
            "holdout_fraction": args.holdout_fraction,
        },
        "transforms_config": {
            "dataset": ds_cfg,
            "component_transforms": [
                {"component_id": c["component_id"],
                 "is_transform": c.get("is_transform", False),
                 "transform_name": c.get("transform_name"),
                 "params": c.get("params", {})}
                for c in getattr(dataset, "component_specs", [])
            ] if hasattr(dataset, "component_specs") else [],
        },
    }
    run_meta_path = os.path.join(args.output_dir, "run_meta.json")
    with open(run_meta_path, "w", encoding="utf-8") as fh:
        json.dump({"tracking": tactile_tracking, "split_spec": split_spec},
                  fh, ensure_ascii=False, indent=2, default=str)
    tracking_summary = {
        "split_file": split_path,
        "split_hash": split_spec["hash"] if split_spec else None,
        "dataset_config_sha256": ds_cfg_hash,
        "encoder_ckpt": args.tactile_encoder_ckpt,
        "encoder_frozen": None if enc_info is None else enc_info["frozen"],
        "component_ids": None if component_info is None
        else component_info["component_ids"],
        "run_meta": run_meta_path,
    }

    def save_checkpoint(filename):
        if args.skip_model_save:
            return
        save_dict = {
            "args": vars(args),
            "model_input_shape": dataset.input_shape,
            "model_num_classes": dataset.num_classes,
            "model_num_domains": len(dataset) - len(args.test_envs),
            "model_hparams": hparams,
            "model_dict": algorithm.state_dict(),
            "tracking": tactile_tracking,
        }
        torch.save(save_dict, os.path.join(args.output_dir, filename))


    last_results_keys = None
    for step in range(start_step, n_steps):
        step_start_time = time.time()
        minibatches_device = [(x.to(device), y.to(device))
            for x,y in next(train_minibatches_iterator)]
        if args.task == "domain_adaptation":
            uda_device = [x.to(device)
                for x,_ in next(uda_minibatches_iterator)]
        else:
            uda_device = None
        step_vals = algorithm.update(minibatches_device, uda_device)
        checkpoint_vals['step_time'].append(time.time() - step_start_time)

        for key, val in step_vals.items():
            checkpoint_vals[key].append(val)

        if (step % checkpoint_freq == 0) or (step == n_steps - 1):
            results = {
                'step': step,
                'epoch': step / steps_per_epoch,
            }

            for key, val in checkpoint_vals.items():
                results[key] = np.mean(val)

            evals = zip(eval_loader_names, eval_loaders, eval_weights)
            for name, loader, weights in evals:
                acc = misc.accuracy(algorithm, loader, weights, device)
                results[name+'_acc'] = acc

            results['mem_gb'] = torch.cuda.max_memory_allocated() / (1024.*1024.*1024.)

            results_keys = sorted(results.keys())
            if results_keys != last_results_keys:
                misc.print_row(results_keys, colwidth=12)
                last_results_keys = results_keys
            misc.print_row([results[key] for key in results_keys],
                colwidth=12)

            results.update({
                'hparams': hparams,
                'args': vars(args),
                'tracking': tracking_summary,
            })

            epochs_path = os.path.join(args.output_dir, 'results.jsonl')
            with open(epochs_path, 'a') as f:
                f.write(json.dumps(results, sort_keys=True) + "\n")

            algorithm_dict = algorithm.state_dict()
            start_step = step + 1
            checkpoint_vals = collections.defaultdict(lambda: [])

            if args.save_model_every_checkpoint:
                save_checkpoint(f'model_step{step}.pkl')

    save_checkpoint('model.pkl')

    with open(os.path.join(args.output_dir, 'done'), 'w') as f:
        f.write('done')
