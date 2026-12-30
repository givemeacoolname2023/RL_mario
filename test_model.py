"""旧测试入口，默认回放能通过前两关的完整游戏权重。"""
import sys

from train_twice import main


if __name__ == "__main__":
    main(["--eval", "--stage", "full", *sys.argv[1:]])
