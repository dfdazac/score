import os
import time
import logging
import argparse

import yaml
import jinja2
from jinja2 import meta
import easydict

import torch
from torch.utils import data as torch_data
from torch import distributed as dist

from torchdrug import core, utils
from torchdrug.utils import comm


logger = logging.getLogger(__file__)


def _dataset_name(cfg):
    dataset_path = os.path.expanduser(cfg.dataset.path).rstrip("/")
    return os.path.basename(dataset_path)


def _build_output_folder_name(cfg):
    folder_name = "%s_gnnqe_%s" % (_dataset_name(cfg), cfg.reranker)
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


def get_root_logger(file=True):
    logger = logging.getLogger("")
    logger.setLevel(logging.INFO)
    format = logging.Formatter("%(asctime)-10s %(message)s", "%H:%M:%S")

    if file:
        handler = logging.FileHandler("log.txt")
        handler.setFormatter(format)
        logger.addHandler(handler)

    return logger


def create_working_directory(cfg):
    world_size = comm.get_world_size()
    if world_size > 1 and not dist.is_initialized():
        comm.init_process_group("nccl", init_method="env://")

    output_root = os.path.expanduser(cfg.output_dir)
    if world_size > 1:
        working_dir = [_build_output_folder_name(cfg) if comm.get_rank() == 0 else None]
        dist.broadcast_object_list(working_dir, src=0)
        working_dir = os.path.join(output_root, working_dir[0])
    else:
        working_dir = os.path.join(output_root, _build_output_folder_name(cfg))

    if comm.get_rank() == 0:
        os.makedirs(working_dir, exist_ok=True)
    comm.synchronize()

    os.chdir(working_dir)
    return working_dir


def detect_variables(cfg_file):
    with open(cfg_file, "r") as fin:
        raw = fin.read()
    env = jinja2.Environment()
    ast = env.parse(raw)
    vars = meta.find_undeclared_variables(ast)
    return vars


def load_config(cfg_file, context=None):
    with open(cfg_file, "r") as fin:
        raw = fin.read()
    template = jinja2.Template(raw)
    instance = template.render(context)
    cfg = yaml.safe_load(instance)
    cfg = easydict.EasyDict(cfg)
    return cfg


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
    vars = {k: utils.literal_eval(v) for k, v in vars._get_kwargs()}

    return args, vars


def apply_runtime_overrides(cfg, args):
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

    cfg.setdefault("do_valid", False)
    cfg.setdefault("do_test", False)
    cfg.setdefault("preference", "none")
    cfg.setdefault("preference_mode", "target")
    cfg.setdefault("reranker", "default")
    cfg.setdefault("alpha", 0.5)
    cfg.setdefault("beta", 0.0)
    cfg.setdefault("wp", 1.0)
    cfg.setdefault("wn", 1.0)
    if "entity_representation_source" not in cfg:
        cfg["entity_representation_source"] = "relation_concat"
    if "kbc_path" not in cfg:
        cfg["kbc_path"] = None
    cfg.setdefault("save_scores", False)
    cfg.setdefault("test_run", False)

    if cfg["kbc_path"] is not None:
        cfg["kbc_path"] = os.path.abspath(os.path.expanduser(cfg["kbc_path"]))

    cfg.task.model.alpha = cfg.alpha
    cfg.task.model.beta = cfg.beta
    cfg.task.model.wp = cfg.wp
    cfg.task.model.wn = cfg.wn
    cfg.task.model.entity_representation_source = cfg["entity_representation_source"]
    cfg.task.model.kbc_path = cfg["kbc_path"]

    return cfg


def build_solver(cfg, dataset):
    train_set, valid_set, test_set = dataset.split()
    if comm.get_rank() == 0:
        logger.warning(dataset)
        logger.warning("#train: %d, #valid: %d, #test: %d" % (len(train_set), len(valid_set), len(test_set)))

    if "fast_test" in cfg:
        if comm.get_rank() == 0:
            logger.warning("Quick test mode on. Only evaluate on %d samples for valid / test." % cfg.fast_test)
        g = torch.Generator()
        g.manual_seed(1024)
        valid_set = torch_data.random_split(valid_set, [cfg.fast_test, len(valid_set) - cfg.fast_test], generator=g)[0]
        test_set = torch_data.random_split(test_set, [cfg.fast_test, len(test_set) - cfg.fast_test], generator=g)[0]
    cfg.task.model.model.num_relation = dataset.num_relation

    task = core.Configurable.load_config_dict(cfg.task)
    cfg.optimizer.params = task.parameters()
    optimizer = core.Configurable.load_config_dict(cfg.optimizer)
    solver = core.Engine(task, train_set, valid_set, test_set, optimizer, **cfg.engine)

    if "checkpoint" in cfg:
        solver.load(cfg.checkpoint)

    return solver
