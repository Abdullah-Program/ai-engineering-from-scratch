import tracemalloc
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter


def exercise_3_tracemalloc():
    print("\n=== Exercise 3: tracemalloc memory tracking ===")
    tracemalloc.start()

    batches = [torch.randn(128, 256) for _ in range(200)]
    big_buffer = torch.randn(2000, 2000)

    snapshot = tracemalloc.take_snapshot()
    for stat in snapshot.statistics("lineno")[:5]:
        print(" ", stat)

    del batches, big_buffer
    tracemalloc.stop()


def exercise_4_tensorboard():
    print("\n=== Exercise 4: TensorBoard overfitting curve ===")
    writer = SummaryWriter("/tmp/tb_runs/overfit_demo")
    for epoch in range(50):
        train_loss = 1.5 * (0.92 ** epoch)
        val_loss = 1.5 * (0.94 ** epoch) + (0.03 * max(0, epoch - 15))
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
    writer.close()
    print("  Logged to /tmp/tb_runs/overfit_demo")


def exercise_5_breakpoint():
    print("\n=== Exercise 5: Interactive breakpoint() ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Linear(16, 4).to(device)
    x = torch.randn(8, 16, device=device)
    target = torch.randint(0, 4, (8,), device=device)

    loss = nn.CrossEntropyLoss()(model(x), target)
    loss.backward()

    print("  At (Pdb), try:  p x.shape   p x.device   p next(model.parameters()).grad   then 'c'")
    breakpoint()


if __name__ == "__main__":
    exercise_3_tracemalloc()
    exercise_4_tensorboard()
    exercise_5_breakpoint()
