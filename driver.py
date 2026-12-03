"""Train and run the State Farm distracted driver classifier."""
import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import tensorflow as tf

from model import ResNet50

CLASSES = tuple(f"c{i}" for i in range(10))


def load_image(path):
    image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.image.resize(image, (64, 64))


def examples(rows, batch_size, training):
    paths, labels = zip(*rows)
    data = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if training:
        data = data.shuffle(len(paths), seed=42)
    data = data.map(lambda path, label: (load_image(path), label),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return data.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train(data, model_path, epochs=10, batch_size=32, held_out=None):
    with (data / "driver_imgs_list.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    drivers = sorted({r["subject"] for r in rows})
    if len(drivers) < 2 or "" in drivers:
        raise ValueError("Training requires at least two identified drivers.")
    if held_out is None:
        held_out = drivers[0]
    if held_out not in drivers:
        raise ValueError(f"Unknown validation driver {held_out!r}.")
    training, validation = [], []
    for row in rows:
        label = CLASSES.index(row["classname"])
        path = data / "imgs/train" / CLASSES[label] / row["img"]
        if not path.is_file():
            raise FileNotFoundError(path)
        group = validation if row["subject"] == held_out else training
        group.append((str(path), label))
    print(f"Validation driver {held_out}: {len(validation)} images; training: {len(training)}")
    tf.keras.utils.set_random_seed(42)
    classifier = ResNet50()
    classifier.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                       metrics=["accuracy"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    return classifier.fit(
        examples(training, batch_size, True),
        validation_data=examples(validation, batch_size, False),
        epochs=epochs,
        shuffle=False,
        callbacks=[tf.keras.callbacks.ModelCheckpoint(
            str(model_path), monitor="val_loss", save_best_only=True)],
    ).history


def predict(model_path, source, output, batch_size=32):
    paths = [source] if source.is_file() else sorted(
        p for p in source.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
    if not paths:
        raise ValueError(f"No JPEG images in {source}")
    classifier = tf.keras.models.load_model(model_path, compile=False)
    images = tf.data.Dataset.from_tensor_slices([str(p) for p in paths]).map(load_image)
    probabilities = classifier.predict(images.batch(batch_size), verbose=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", newline="", dir=output.parent, delete=False) as f:
        writer = csv.writer(f)
        writer.writerow(("img", *CLASSES))
        for path, values in zip(paths, probabilities, strict=True):
            writer.writerow((path.name, *values))
    Path(f.name).replace(output)
    print(f"Wrote {len(paths)} predictions to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    folds = commands.add_parser("cross-validate")
    folds.add_argument("--output", type=Path, default=Path("artifacts/folds"))
    for command in (fit, folds):
        command.add_argument("--data", type=Path, default=Path("dataset"))
        command.add_argument("--epochs", type=int, default=10)
    fit.add_argument("--held-out", help="subject ID to reserve for validation")
    infer = commands.add_parser("predict")
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument("--output", type=Path, default=Path("artifacts/predictions.csv"))
    for command in (fit, infer):
        command.add_argument("--model", type=Path, default=Path("artifacts/driver.keras"))
    for command in (fit, folds, infer):
        command.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.command != "predict" and args.epochs < 1):
        parser.error("Epochs and batch size must be positive.")
    if args.command == "train":
        train(args.data, args.model, args.epochs, args.batch_size, args.held_out)
    elif args.command == "cross-validate":
        with (args.data / "driver_imgs_list.csv").open(newline="") as source:
            drivers = sorted({row["subject"] for row in csv.DictReader(source)})
        if len(drivers) < 2:
            parser.error("Cross-validation requires at least two drivers.")
        for index, subject in enumerate(drivers):
            tf.keras.backend.clear_session()
            checkpoint = args.output / f"fold_{index}.keras"
            history = train(args.data, checkpoint, args.epochs, args.batch_size, subject)
            best = min(range(len(history["val_loss"])), key=history["val_loss"].__getitem__)
            with checkpoint.with_suffix(".csv").open("w", newline="") as result:
                writer = csv.writer(result)
                writer.writerow(("subject", "epoch", "val_loss", "val_accuracy"))
                writer.writerow((subject, best + 1, history["val_loss"][best],
                                 history["val_accuracy"][best]))
    else:
        predict(args.model, args.input, args.output, args.batch_size)
