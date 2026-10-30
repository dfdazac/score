import os
import sys
import ast
import copy
import time
import logging
import argparse

import yaml
import jinja2
from jinja2 import meta
import easydict

import torch
from torch import distributed as dist
from torch_geometric.data import Data
from torch_geometric.datasets import RelLinkPredDataset, WordNet18RR

from ultra import models, datasets


logger = logging.getLogger(__file__)


_DATASET_NAME_BY_CLASS = {
    "FB15k237LogicalQuery": "fb15k237-betae",
    "NELL995LogicalQuery": "nell-betae",
}


def _dataset_name(cfg):
    dataset_root = os.path.expanduser(cfg.dataset.root).rstrip("/")
    root_name = os.path.basename(dataset_root)
    if root_name and root_name != "data":
        return root_name
    return _DATASET_NAME_BY_CLASS.get(cfg.dataset["class"], cfg.dataset["class"])


def _build_output_folder_name(cfg):
    folder_name = "%s_ultraquery_%s" % (_dataset_name(cfg), cfg.reranker)
    if cfg.reranker == "cosine":
        folder_name += "_%s_%s" % (cfg.alpha, cfg.beta)
    elif cfg.reranker == "score":
        folder_name += "_%s_%s" % (cfg.wp, cfg.wn)
    entity_representation_source = cfg.get("entity_representation_source", "relation_concat")
    if entity_representation_source != "relation_concat":
        folder_name += "_%s" % entity_representation_source
    if cfg.get("do_valid", False):
        folder_name += "_valid"
    if cfg.get("do_test", False):
        folder_name += "_test"
    folder_name += "_%s_%s_%d" % (cfg.preference, cfg.preference_mode, int(time.time()))
    return folder_name


def detect_variables(cfg_file):
    with open(cfg_file, "r") as fin:
        raw = fin.read()
    env = jinja2.Environment()
    tree = env.parse(raw)
    vars = meta.find_undeclared_variables(tree)
    return vars


def load_config(cfg_file, context=None):
    with open(cfg_file, "r") as fin:
        raw = fin.read()
    template = jinja2.Template(raw)
    instance = template.render(context)
    cfg = yaml.safe_load(instance)
    cfg = easydict.EasyDict(cfg)
    return cfg


def literal_eval(string):
    try:
        return ast.literal_eval(string)
    except (ValueError, SyntaxError):
        return string


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", help="yaml configuration file", required=True)
    parser.add_argument("-s", "--seed", help="random seed for PyTorch", type=int, default=1024)
    parser.add_argument("--do_valid", action="store_true")
    parser.add_argument("--do_test", action="store_true")
    parser.add_argument("--preference", choices=["positive", "negative", "mixed", "none"], default=None)
    parser.add_argument("--preference_mode", choices=["target", "full"], default=None)
    parser.add_argument("--reranker", choices=["default", "cosine", "score"], default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--wp", type=float, default=None)
    parser.add_argument("--wn", type=float, default=None)
    parser.add_argument("--entity_representation_source", choices=["relation_concat", "complex"], default=None)
    parser.add_argument("--kbc_path", type=str, default=None)
    parser.add_argument("--save_scores", action="store_true")
    parser.add_argument("--test_run", action="store_true")

    args, unparsed = parser.parse_known_args()
    # get dynamic arguments defined in the config file
    vars = detect_variables(args.config)
    parser = argparse.ArgumentParser()
    for var in vars:
        parser.add_argument("--%s" % var, required=True)
    vars = parser.parse_known_args(unparsed)[0]
    vars = {k: literal_eval(v) for k, v in vars._get_kwargs()}

    return args, vars


def apply_runtime_overrides(cfg, args):
    def ensure_default(key, value):
        if key not in cfg:
            cfg[key] = value
        setattr(cfg, key, cfg[key])

    if args.do_valid:
        cfg.do_valid = True
    if args.do_test:
        cfg.do_test = True

    overrides = {
        "preference": args.preference,
        "preference_mode": args.preference_mode,
        "reranker": args.reranker,
        "alpha": args.alpha,
        "beta": args.beta,
        "wp": args.wp,
        "wn": args.wn,
        "entity_representation_source": args.entity_representation_source,
        "kbc_path": args.kbc_path,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value

    if args.save_scores:
        cfg.save_scores = True
    if args.test_run:
        cfg.test_run = True

    ensure_default("do_valid", False)
    ensure_default("do_test", False)
    ensure_default("preference", "none")
    ensure_default("preference_mode", "target")
    ensure_default("reranker", "default")
    ensure_default("alpha", 0.5)
    ensure_default("beta", 0.0)
    ensure_default("wp", 1.0)
    ensure_default("wn", 1.0)
    ensure_default("entity_representation_source", "relation_concat")
    ensure_default("kbc_path", None)
    ensure_default("save_scores", False)
    ensure_default("test_run", False)

    if cfg.kbc_path is not None:
        cfg.kbc_path = os.path.abspath(os.path.expanduser(cfg.kbc_path))

    cfg.model.alpha = cfg.alpha
    cfg.model.beta = cfg.beta
    cfg.model.wp = cfg.wp
    cfg.model.wn = cfg.wn
    cfg.model.entity_representation_source = cfg.entity_representation_source
    cfg.model.kbc_path = cfg.kbc_path

    return cfg


def get_root_logger(file=True):
    format = "%(asctime)-10s %(message)s"
    datefmt = "%H:%M:%S"
    logging.basicConfig(format=format, datefmt=datefmt)
    logger = logging.getLogger("")
    logger.setLevel(logging.INFO)

    if file:
        handler = logging.FileHandler("log.txt")
        format = logging.Formatter(format, datefmt)
        handler.setFormatter(format)
        logger.addHandler(handler)

    return logger


def get_rank():
    if dist.is_initialized():
        return dist.get_rank()
    if "RANK" in os.environ:
        return int(os.environ["RANK"])
    return 0


def get_world_size():
    if dist.is_initialized():
        return dist.get_world_size()
    if "WORLD_SIZE" in os.environ:
        return int(os.environ["WORLD_SIZE"])
    return 1


def synchronize():
    if get_world_size() > 1:
        dist.barrier()


def get_device(cfg):
    if cfg.train.gpus:
        device = torch.device(cfg.train.gpus[get_rank()])
    else:
        device = torch.device("cpu")
    return device


def create_working_directory(cfg):
    world_size = get_world_size()
    if cfg.train.gpus is not None and len(cfg.train.gpus) != world_size:
        error_msg = "World size is %d but found %d GPUs in the argument"
        if world_size == 1:
            error_msg += ". Did you launch with `python -m torch.distributed.launch`?"
        raise ValueError(error_msg % (world_size, len(cfg.train.gpus)))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", init_method="env://")

    output_root = os.path.expanduser(cfg.output_dir)
    if world_size > 1:
        working_dir = [_build_output_folder_name(cfg) if get_rank() == 0 else None]
        dist.broadcast_object_list(working_dir, src=0)
        working_dir = os.path.join(output_root, working_dir[0])
    else:
        working_dir = os.path.join(output_root, _build_output_folder_name(cfg))

    if get_rank() == 0:
        os.makedirs(working_dir, exist_ok=True)
    synchronize()

    os.chdir(working_dir)
    return working_dir


def build_dataset(cfg):
    data_config = copy.deepcopy(cfg.dataset)
    cls = data_config.pop("class")

    ds_cls = getattr(datasets, cls)
    dataset = ds_cls(**data_config)

    if get_rank() == 0:
        logger.warning("%s dataset" % (cls if "version" not in cfg.dataset else f'{cls}({cfg.dataset.version})'))
        if cls != "JointDataset":
            logger.warning("#train: %d, #valid: %d, #test: %d" %
                        (dataset[0].target_edge_index.shape[1], dataset[1].target_edge_index.shape[1],
                            dataset[2].target_edge_index.shape[1]))
        else:
            logger.warning("#train: %d, #valid: %d, #test: %d" %
                           (sum(d.target_edge_index.shape[1] for d in dataset._data[0]),
                            sum(d.target_edge_index.shape[1] for d in dataset._data[1]),
                            sum(d.target_edge_index.shape[1] for d in dataset._data[2]),
                            ))

    return dataset
