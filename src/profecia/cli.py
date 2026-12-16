"""Commands for data preparation, partitions, search and fitting."""
import argparse
import json
from .data.config import load_config, describe_config
from .data.master import build_master_table, verify_master


def main(argv=None):
    parser = argparse.ArgumentParser(description="PROFECIA data and model workflow")
    parser.add_argument("command", choices=["plan", "build", "verify", "split", "cv", "train", "migrate-config"])
    parser.add_argument("--config", default="config/data.toml")
    parser.add_argument("--directory", help="Master-table directory for verify")
    parser.add_argument("--hashes", action="store_true", help="Verify all product content fingerprints")
    parser.add_argument("--case", help="Case to run; default selects the configured saved cases")
    args = parser.parse_args(argv)
    if args.command == "migrate-config":
        from .configuration import migrate_configuration
        print(json.dumps(migrate_configuration(args.config), indent=2))
    elif args.command in ["split", "cv", "train", "migrate-config"]:
        from .training.config import load_train_config, stage_configs, selected_cases
        from .splitting.dataset import prepare_splits, split_inventory
        path="config/train.toml" if args.config=="config/data.toml" else args.config
        if args.command=="split":
            config=load_train_config(path,stage="split");root=prepare_splits(config)
            print("Partitions:",root);print(split_inventory(root).to_string(index=False))
        else:
            from pathlib import Path
            from .training.workflow import search_jobs,select_best,train_final
            from .training.runner import run_jobs
            configs=stage_configs(path,"cv" if args.command=="cv" else "training")
            first=next(iter(configs.values()))
            cases=[args.case] if args.case else selected_cases(first,Path(first['split_directory']))
            for case in cases:
                for config in configs.values():
                    root=Path(config['split_directory'])
                    if args.command=="cv":
                        run_jobs(search_jobs(config,root,case),config['cv']['n_jobs'],config['cv']['verbose']>0)
                        print(json.dumps(select_best(config,root,case),indent=2))
                    else:print("Final model:",train_final(config,root,case))
    elif args.command == "plan":
        cfg = load_config(args.config)
        print(describe_config(cfg).to_string(index=False))
        print(json.dumps(cfg.selection(), ensure_ascii=False, indent=2))
        print("Output:", cfg.output_dir)
    elif args.command == "build":
        result = build_master_table(args.config)
        print(json.dumps(dict(output_dir=result["output_dir"], reused=result["reused"],
                              **result["summary"]), ensure_ascii=False, indent=2))
    else:
        directory = args.directory or load_config(args.config).output_dir
        print(json.dumps(verify_master(directory, args.hashes)["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
