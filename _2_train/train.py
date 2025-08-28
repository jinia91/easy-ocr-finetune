import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from pathlib import Path
from time import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.nn import DataParallel
import torch.nn.init as init
import torch.backends.cudnn as cudnn
from torch.optim import Adam, Adadelta
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from utils import (
    get_elapsed_time,
    CTCLabelConverter,
    AttnLabelConverter,
    Averager
)
from dataset import (
    hierarchical_dataset,
    AlignCollate,
)
from model import Model
from test import validation

cudnn.benchmark = True
cudnn.deterministic = False
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def train(config, amp=False):
    experiment_dir = Path(__file__).parent/f"saved_models/{config.experiment_name}"
    experiment_dir.mkdir(parents=True, exist_ok=True)

    dashed_line = "-" * 80
    """ Dataset preparation """
    if not config.data_filtering_off:
        print(dashed_line)
        print("Filtering the images containing characters not in `config.character`")
        print("Filtering the images whose label is longer than `config.batch_max_length`")

    config.select_data = config.select_data.split("-")
    config.batch_ratio = config.batch_ratio.split("-")

    AlignCollate_train = AlignCollate(
        img_height=config.img_height,
        img_width=config.img_width,
        keep_ratio_with_pad=config.PAD,
        contrast_adjust=config.contrast_adjust
    )
    train_dataset, train_dataset_log = hierarchical_dataset(root=config.train_data, config=config)
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=int(config.workers),
        prefetch_factor=100,
        collate_fn=AlignCollate_train,
        pin_memory=False,
        drop_last=True
    )

    log = open(experiment_dir/"log_dataset.txt", mode='a', encoding="utf8")
    log.write(train_dataset_log)

    AlignCollate_val = AlignCollate(
        img_height=config.img_height,
        img_width=config.img_width,
        keep_ratio_with_pad=config.PAD,
        contrast_adjust=config.contrast_adjust
    )
    val_dataset, val_dataset_log = hierarchical_dataset(root=config.val_data, config=config)
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=int(config.workers),
        prefetch_factor=10,
        collate_fn=AlignCollate_val,
        pin_memory=False,
        drop_last=True

    )
    log.write(val_dataset_log)

    print("-" * 80)
    log.write("-" * 80 + '\n')
    log.close()

    """ Model configuration """
    if "CTC" in config.Prediction:
        converter = CTCLabelConverter(config.character)
    else:
        converter = AttnLabelConverter(config.character)
    config.num_class = len(converter.character)

    if config.rgb:
        config.input_channel = 3

    model = Model(config)

    if config.continue_from != "":
        state = torch.load(config.continue_from, map_location=device)
        if config.new_prediction:
            model.Prediction = nn.Linear(
                model.SequenceModeling_output, len(state['module.Prediction.weight'])
            )

        model = DataParallel(model).to(device)
        print(
            f"Loaded trained parameters from checkpoint\n\
                '{config.continue_from}'"
        )
        if config.strict:
            model.load_state_dict(state)
        else:
            model.load_state_dict(state, strict=False)
        if config.new_prediction:
            model.module.Prediction = nn.Linear(model.module.SequenceModeling_output, config.num_class)
            for name, param in model.module.Prediction.named_parameters():
                if 'bias' in name:
                    init.constant_(param, 0.0)
                elif 'weight' in name:
                    init.kaiming_normal_(param)
            model = model.to(device)
    else:
        # Weight initialization
        for name, param in model.named_parameters():
            if 'localization_fc2' in name:
                print(f'Skip {name} as it is already initialized')
                continue
            try:
                if 'bias' in name:
                    init.constant_(param, 0.0)
                elif 'weight' in name:
                    init.kaiming_normal_(param)
            except Exception as e:  # For batch normalization.
                if 'weight' in name:
                    param.data.fill_(1)
                continue
        model = DataParallel(model).to(device)

    model.train()

    """ Loss function """
    if "CTC" in config.Prediction:
        criterion = nn.CTCLoss(zero_infinity=True).to(device)
    else:
        criterion = nn.CrossEntropyLoss(ignore_index=0).to(device)  # ignore [GO] token = ignore index 0
    # Loss averager
    loss_avg = Averager()

    # Freeze some layers
    try:
        if config.freeze_FeatureExtraction:
            for param in model.module.FeatureExtraction.parameters():
                param.requires_grad = False
        if config.freeze_SequenceModeling:
            for param in model.module.SequenceModeling.parameters():
                param.requires_grad = False
    except:
        pass

    # Filter that only require gradient decent
    filtered_parameters = list()
    params_num = list()
    for p in filter(lambda p: p.requires_grad, model.parameters()):
        filtered_parameters.append(p)
        params_num.append(np.prod(p.size()))
    print(f"Total number of trainable parameters: {sum(params_num):,}")

    """ Optimizer """
    if config.adam:
        optimizer = Adam(params=filtered_parameters, lr=config.lr, betas=(config.beta1, 0.999), weight_decay=config.weight_decay)
    else:
        optimizer = Adadelta(params=filtered_parameters, lr=config.lr, rho=config.rho, eps=config.eps)
    # print("optimizer:")
    # print(f"    {optimizer}")

    """ Final configs """
    with open(experiment_dir/"config.txt", mode='a', encoding="utf8") as f:
        config_log = '------------ Configuration -------------\n'
        args = vars(config)
        for k, v in args.items():
            config_log += f'{str(k)}: {str(v)}\n'
        config_log += '---------------------------------------\n'
        print(config_log)
        f.write(config_log)

    """ Start training """
    start_time = time()
    best_accuracy = -1
    best_norm_ed = -1

    scaler = GradScaler()
    t1 = time()
    total_step = config.num_epochs * len(train_loader)
    print(f"Total step: {total_step} 학습 시작")
    for epoch in range(config.num_epochs):
        print(f"Epoch {epoch+1} / {config.num_epochs}")
        epoch_total_step = len(train_loader)
        for batch, (image_tensors, labels) in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            if amp:
                with autocast():
                    image = image_tensors.to(device)
                    text, length = converter.encode(labels, batch_max_length=config.batch_max_length)
                    batch_size = image.size(0)

                    if "CTC" in config.Prediction:
                        preds = model(image, text).log_softmax(2)
                        preds_size = torch.IntTensor([preds.size(1)] * batch_size)
                        preds = preds.permute(1, 0, 2)
                        cudnn.enabled = False
                        loss = criterion(preds, text.to(device), preds_size.to(device), length.to(device))
                        cudnn.enabled = True
                    else:
                        preds = model(image, text[:, :-1])  # Align with Attention.forward
                        target = text[:, 1:]  # Without [GO] Symbol
                        loss = criterion(preds.view(-1, preds.shape[-1]), target.contiguous().view(-1))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                image = image_tensors.to(device)
                text, length = converter.encode(labels, batch_max_length=config.batch_max_length)
                batch_size = image.size(0)

                if "CTC" in config.Prediction:
                    preds = model(image, text).log_softmax(2)
                    preds_size = torch.IntTensor([preds.size(1)] * batch_size)
                    preds = preds.permute(1, 0, 2)
                    cudnn.enabled = False
                    loss = criterion(preds, text.to(device), preds_size.to(device), length.to(device))
                    cudnn.enabled = True
                else:
                    preds = model(image, text[:, :-1])  # Align with Attention.forward
                    target = text[:, 1:]  # Without [GO] Symbol
                    loss = criterion(preds.view(-1, preds.shape[-1]), target.contiguous().view(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=config.grad_clip)
                optimizer.step()
            loss_avg.add(loss)

            # Validation part
            if ((batch % config.val_period == 0) and (batch != 0)) or batch == 1 or batch == epoch_total_step:
                print(f"학습 완료 Training time: {get_elapsed_time(t1)}")
                print("Validation Start")

                t1 = time()
                with open(experiment_dir/"log_train.txt", mode='a', encoding="utf8") as log:
                    model.eval()
                    with torch.no_grad():
                        (
                            val_loss,
                            current_accuracy,
                            current_norm_ed,
                            preds,
                            confidence_score,
                            labels,
                            infer_time,
                            length_of_data
                        ) = validation(
                            model=model,
                            criterion=criterion,
                            val_loader=val_loader,
                            converter=converter,
                            config=config,
                            device=device
                        )

                    model.train()

                    # Training loss and valation loss 기록
                    loss_log = f"[Epoch {epoch+1} / {config.num_epochs}, Step {batch+1} / {epoch_total_step}] \nTraining loss: {loss_avg.val()} | Validation loss: {val_loss} | Total {get_elapsed_time(start_time)} elapsed"
                    loss_avg.reset()

                    current_model_log = f'{"Current accuracy"}: {current_accuracy} | {"Current normalized edit distance"}: {current_norm_ed}'

                    # Keep best accuracy model (on validation set)
                    if current_accuracy > best_accuracy:
                        best_accuracy = current_accuracy
                        torch.save(
                            model.state_dict(), experiment_dir/"best_accuracy.pth"
                        )
                    if current_norm_ed > best_norm_ed:
                        best_norm_ed = current_norm_ed
                        torch.save(
                            model.state_dict(), experiment_dir/"best_norm_ed.pth"
                        )
                    best_model_log = f'{"Best accuracy":17s}: {best_accuracy:0.3f} | {"Best normalized edit distance":30s}: {best_norm_ed:0.4f}'

                    loss_model_log = f'{loss_log}\n{current_model_log}\n{best_model_log}'
                    print(loss_model_log)
                    log.write(loss_model_log + '\n')

                    # Show some predicted results.
                    head = f'{"Ground Truth":25s}  |  {"Prediction":25s}  |  Confidence Score & T/F'
                    predicted_result_log = f'{dashed_line}\n{head}\n{dashed_line}\n'

                    start = random.randint(0, len(labels) - config.show_number)
                    for gt, pred, confidence in zip(
                        labels[start: start + config.show_number],
                        preds[start: start + config.show_number],
                        confidence_score[start: start + config.show_number]
                    ):
                        if 'Attn' in config.Prediction:
                            gt = gt[: gt.find('[s]')]
                            pred = pred[: pred.find('[s]')]

                        predicted_result_log += f"{gt:25s} | {pred:25s} | {confidence:0.4f}\t{str(pred == gt)}\n"
                    predicted_result_log += f'{dashed_line}'
                    print(predicted_result_log)
                    log.write(predicted_result_log + '\n')
                    print(f"검증 완료 Validation time: {get_elapsed_time(t1)}\n")
                    t1 = time()
           # 주기적 백업
            if (batch + 1) % 10000 == 0:
                torch.save(
                    model.state_dict(), experiment_dir/f"iter_epoch{epoch+1}_step{batch+1}.pth"
                )

