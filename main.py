import os
import gc
import inspect
import sys
import re
import pandas as pd
import numpy as np
import importlib
import optuna_utils
from pathlib import Path
from time import time
from utils import evaluate_model, optimize_thresholds_coordinate_descent, predict_with_thresholds, evaluate_with_thresholds
from datetime import datetime

from sklearn.metrics import confusion_matrix, classification_report, f1_score

from datareader import gen_datareader

import argparse  

def zero_one_float_type(arg):
    try:
        f = float(arg)
    except ValueError:    
        raise argparse.ArgumentTypeError("Must be a floating point number")
    if f < 0 or f > 1:
        raise argparse.ArgumentTypeError("Argument must be between 0 and 1")
    return f

parser = argparse.ArgumentParser()
parser.add_argument('--datasets', required=True)
parser.add_argument('--model_name', required=True)
parser.add_argument('--ispl_datareader', action='store_true')
parser.add_argument('--class_weight', action='store_true')
parser.add_argument('--epochs', type=int, default=350)
parser.add_argument('--boot_strap_epochs', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--early_stopping_patience', type=int, default=50)
parser.add_argument('--shuffle_on_train', action='store_true')
parser.add_argument('--lr_magnif', type=float, default=1)
parser.add_argument('--lr_magnif_on_plateau', type=float, default=0.8)
parser.add_argument('--reduce_lr_on_plateau_patience', type=int, default=10)
parser.add_argument('--lr_auto_adjust_based_bs', action='store_true')
parser.add_argument('--mixed_precision', default=None)
parser.add_argument('--pretrained_model', default=None)
parser.add_argument('--label_smoothing', type=zero_one_float_type, default=0.0, help='0 disables the feature, min=0, max=1')
parser.add_argument('--skip_train', action='store_true')
parser.add_argument('--load_weights_only', action='store_true')
parser.add_argument('--best_selection_metrics', default='mf1')
parser.add_argument('--optuna', action='store_true')
parser.add_argument('--optuna_study_suffix', default='')
parser.add_argument('--optuna_num_of_trial', type=int, default=10)
parser.add_argument('--optuna_nsga_ii_population_size', type=int, default=32)
parser.add_argument('--optuna_predefine_params_N', type=int, default=0,
        help='0 disables the feature, and -1 uses the value of optuna_nsga_ii_population_size')
parser.add_argument('--optuna_elite_max', type=int, default=0,
        help='Max number of elite Pareto front trials to re-inject (0=disabled)')
parser.add_argument('--optuna_predefined_trials_dir', default='optuna_predefined_trials')
parser.add_argument('--optuna_invalid_predefined_trials_dir', default='optuna_invalid_predefined_trials')
parser.add_argument('--optuna_running_predefined_trials_dir', default='optuna_running_predefined_trials')
parser.add_argument('--optuna_finished_predefined_trials_dir', default='optuna_finished_predefined_trials')
parser.add_argument('--optuna_committed_results_dir', default='optuna_committed_results')
parser.add_argument('--optuna_tell_predefined_trial_results', action='store_true')
parser.add_argument('--optuna_run_a_predefined_trial', default=None, help='If a predefined trial path is set, run it.')
parser.add_argument('--downsampling_ignore_rate', type=float, default=0)
parser.add_argument('--tensorboard', action='store_true')
parser.add_argument('--use_data_normalization', action='store_true')
parser.add_argument('--show_epoch_time_detail', action='store_true')
parser.add_argument('--keras_no_jit', action='store_true')
parser.add_argument('--tf_debug_v2', action='store_true')
parser.add_argument('--tf_debug_v2_log_dir', default='tfdbg2_logdir')
parser.add_argument('--config_overrides', default=None,
                    help='Override model config values. Format: key=value,key=value (values are auto-cast to int/float)')
parser.add_argument('--write_result_json', default=None,
                    help='Write training results to this JSON path (non-Optuna mode)')
parser.add_argument('--optuna_num_seeds', type=int, default=1,
                    help='Number of seeds per trial for aggregation (1=no aggregation)')
parser.add_argument('--file_prefix_postfix', default=None,
                    help='Postfix appended to file_prefix for isolating model files (e.g. checkpoints, reports)')
parser.add_argument('--file_prefix_override', default=None,
                    help='Override file_prefix entirely (no timestamp). Use for predictable model save paths.')

args = parser.parse_args()

import optuna
import logging
import sys
# Add stream handler of stdout to show the messages
optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))

total_prediction = []
total_true = []

epochs = args.epochs
batch_size = args.batch_size
early_stopping_patience = args.early_stopping_patience
reduce_lr_on_plateau_patience = args.reduce_lr_on_plateau_patience
shuffle_on_train = args.shuffle_on_train
lr_magnif = args.lr_magnif
downsampling_ignore_rate = args.downsampling_ignore_rate
if not (0<= downsampling_ignore_rate < 1):
    sys.exit(f"Invalid downsampling_ignore_rate, {downsampling_ignore_rate}. Valid range is 0<= rate < 1.")
    
pd.set_option('display.max_rows', 400)
pd.set_option('display.max_columns', 200)

# it is not suitable for many case.
# not recommended
if args.lr_auto_adjust_based_bs and batch_size != 64:
    # Learning Rates as a Function of Batch Size: A Random Matrix Theory Approach to Neural Network Training
    # Diego Granziol, Stefan Zohren, Stephen Roberts
    # for Adam
    lr_magnif *= np.sqrt(batch_size)/np.sqrt(64) # it seems to big

datasets = eval(args.datasets) 
model_name = args.model_name
training_id = f'{time()*1000:.0f}'

print("===============")
print(f"{datasets=}")
print(f"{model_name=}")
print("===============")


IS_TF = False
# ...................................................................................#
# init framework
# ...................................................................................#
mod = importlib.import_module(f'models.{model_name}')
framework_name  = mod.get_dnn_framework_name()
if framework_name in ('keras', 'tensorflow'):
    from keras_utils import IS_KERAS_VERSION_GE_3
    if IS_KERAS_VERSION_GE_3:
        import keras
        if keras.config.backend() == 'tensorflow':
            IS_TF = True
    else:
        from tensorflow import keras

    if framework_name == 'tensorflow':
        IS_TF = True

    if  IS_TF:
        import tensorflow as tf
        gpus = tf.config.experimental.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        # ...................................................................................#
        # for debug
        if args.tf_debug_v2:
            debug_log_dir = args.tf_debug_v2_log_dir
            os.makedirs(debug_log_dir, exist_ok=True)
            tf.config.set_soft_device_placement(True) # necessary for TPU
            tf.debugging.experimental.enable_dump_debug_info(
                    debug_log_dir,
                    tensor_debug_mode="FULL_HEALTH",
                    circular_buffer_size=-1)
        # ...................................................................................#

    if args.mixed_precision is not None:
        keras.mixed_precision.set_global_policy(args.mixed_precision)

elif framework_name in ('pytorch', 'torch'):
    import torch
else:
    raise NotImplementedError("Invalid DNN framework is specified. {framework_name=}")
# ...................................................................................#

for dataset in datasets:

    dataset_origin = dataset.split('-')[0]
    if args.file_prefix_override:
        file_prefix = args.file_prefix_override
    else:
        file_prefix = f"{training_id}_{model_name}_{dataset}"
        if args.file_prefix_postfix:
            file_prefix = f"{file_prefix}_{args.file_prefix_postfix}"

    if args.optuna and not args.optuna_run_a_predefined_trial and not args.optuna_tell_predefined_trial_results:
        if args.optuna_study_suffix:
            study_name = f'{model_name}_{dataset}_{args.optuna_study_suffix}'  # Unique identifier of the study.
        else:
            study_name = f'{model_name}_{dataset}'  # Unique identifier of the study.
        study_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", study_name)
        storage_name = f"sqlite:///{study_name}.db"

        directions = ["maximize", "maximize"]
        try:
            directions = mod.get_optim_optional_objective_value_order(directions, dataset)
        except AttributeError:
            pass
        #except TypeError as e:
        #    pass

        study = optuna.create_study(directions=directions,
                                    study_name=study_name, 
                                    storage=storage_name, 
                                    sampler=optuna.samplers.NSGAIISampler(population_size=args.optuna_nsga_ii_population_size),
                                    load_if_exists=True)


    if args.ispl_datareader:
        from ispl_utils import load_dataset, get_loss_and_activation
        X_train, y_train, X_val, y_val, X_test, y_test, labels, n_classes = load_dataset(dataset)
        recommended_out_loss, recommended_out_activ = get_loss_and_activation(dataset)
        file_prefix = f"{file_prefix}_ispl-datareader"
    else:
        dr = gen_datareader(dataset)
        X_train, y_train, X_val, y_val, X_test, y_test, labels, n_classes = dr.gen_ispl_style_set()
        recommended_out_loss, recommended_out_activ = dr.recommended_out_loss, dr.recommended_out_activ

    if args.label_smoothing > 0:
        if IS_TF:
            recommended_out_loss = keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        else:
            raise NotImplementedError(f'label_smoothing is supported on tf only')

    if downsampling_ignore_rate > 0:
        def downsampling(X, y):
            assert X.shape[0] == y.shape[0]
            _len = X.shape[0]
            _ix = np.round(np.linspace(0, _len-1, round(_len*(1-downsampling_ignore_rate)))).astype(int)
            return X[_ix], y[_ix]
        X_train, y_train = downsampling(X_train, y_train)
        X_val, y_val = downsampling(X_val, y_val)
        X_test, y_test = downsampling(X_test, y_test)

    normalization_mean = None
    normalization_std = None
    if args.use_data_normalization:

        _sp = X_train.shape
        _mean = np.mean(X_train.reshape((_sp[0]*_sp[1],_sp[2])), axis=0, keepdims=True)
        _std  = np.std(X_train.reshape((_sp[0]*_sp[1],_sp[2])), axis=0, keepdims=True)
        X_train = (X_train-_mean)/_std
        X_val   = (X_val-_mean)/_std
        X_test  = (X_test-_mean)/_std

        normalization_mean = _mean
        normalization_std = _std

    _file_prefix = file_prefix

    # Models to run
    try:
        # Loss and acc
        METRICS = [
            'accuracy'
        ]

        def objective(trial):

            if trial is not None:
                file_prefix = f'{_file_prefix}_trial-{trial.number}'
            else:
                file_prefix = f'{_file_prefix}'

            # Report Generation
            report_name = os.path.join("reports", dataset_origin, f"{file_prefix}_report.txt")
            os.makedirs(os.path.dirname(report_name), exist_ok=True)

            # Path to images
            img_path = os.path.join("images", dataset_origin, file_prefix)
            os.makedirs(img_path, exist_ok=True)

            with open(report_name, "w") as report:
                print("################# Information #################")
                print(f"Dataset: {dataset}")
                print(f"Training_id: {training_id}")
                print(f"Epochs: {epochs}")
                print(f"Train:{X_train.shape} | {y_train.shape}")
                print(f"Validation:{X_val.shape} | {y_val.shape}")
                print(f"Test:{X_test.shape} | {y_test.shape}")

                print(f"Models being trained : {model_name}")

                report.write(f"This is the report for the {dataset} Dataset\n\n")

                report.write('################### Args ###################\n')
                _vars = vars(args)
                for _k in _vars:
                    report.write(f'{_k}: {_vars[_k]}\n')
                report.write('############################################\n\n')

                report.write("Data Distribution: \n\n")
                report.write(f"Train:  X -> {X_train.shape} Class count -> {list(np.bincount(y_train.argmax(1)))} \n\n"
                             f"{pd.DataFrame(y_train.mean(axis=0) * 100, index=labels, columns=['frequency'])}\n\n")
                report.write(f"Validation:  X -> {X_val.shape} Class count -> {list(np.bincount(y_val.argmax(1)))} \n\n"
                             f"{pd.DataFrame(y_val.mean(axis=0) * 100, index=labels, columns=['frequency'])}\n\n")
                report.write(f"Test:  X -> {X_test.shape} Class count -> {list(np.bincount(y_test.argmax(1)))} \n\n"
                             f"{pd.DataFrame(y_test.mean(axis=0) * 100, index=labels, columns=['frequency'])}\n\n")

                start = time()

                if normalization_mean is not None:
                    report.write('############################################\n\n')
                    report.write("Data Normalization: \n")
                    report.write(f"Means: {normalization_mean} \n")
                    report.write(f"STDs: {normalization_std} \n\n")

                    print('############################################\n')
                    print("Data Normalization")
                    print(f"Means: {normalization_mean}")
                    print(f"STDs: {normalization_std}\n")
                    print('############################################\n')


                print('###############################################################################')
                print(f"Training {model_name} : {datetime.now()}")
                print('###############################################################################')
                log_dir = None
                if args.tensorboard:
                    log_dir = os.path.abspath(os.path.join('logs', 'fit', dataset, file_prefix))
                    os.makedirs(log_dir, exist_ok=True)

                if framework_name in ('tensorflow', 'keras'):
                    # .keras model is faster than .h5 on keras3. (on Keras2, .h5 is better)
                    save_name = os.path.abspath(os.path.join('trained_models', dataset, f"{file_prefix}.{'keras' if IS_KERAS_VERSION_GE_3 else 'h5'}")) 
                elif framework_name in ('pytorch', 'torch'):
                    save_name = os.path.abspath(os.path.join('trained_models', dataset, f"{file_prefix}.pkl"))
                else:
                    raise NotImplementedError("Invalid DNN framework is specified. {framework_name=}")

                input_shape = X_train.shape

                model = None
                clw = args.class_weight
                for _ in range(1):

                    try:
                        # Parse config_overrides once
                        _config_overrides = {}
                        if args.config_overrides:
                            for kv in args.config_overrides.split(','):
                                k, v = kv.split('=')
                                k = k.strip()
                                v = v.strip()
                                for cast in (int, float):
                                    try:
                                        v = cast(v)
                                        break
                                    except ValueError:
                                        continue
                                _config_overrides[k] = v

                        if args.optuna:
                            hyperparameters  = mod.get_optim_config(dataset, trial, lr_magnif=lr_magnif)
                        else:
                            # Only some models take config_overrides here; for the others, the update below is enough
                            takes = 'config_overrides' in inspect.signature(mod.get_config).parameters
                            hyperparameters  = mod.get_config(dataset, lr_magnif=lr_magnif,
                                                              **({'config_overrides': _config_overrides} if takes else {}))

                        hyperparameters.update(_config_overrides)

                        if args.pretrained_model is not None and args.skip_train and not args.load_weights_only:
                            if framework_name in ('tensorflow', 'keras'):
                                model = keras.saving.load_model(args.pretrained_model)
                        else:
                            model = mod.gen_model(input_shape, n_classes, 
                                                  recommended_out_loss, recommended_out_activ, 
                                                  METRICS, hyperparameters)

                        if args.pretrained_model is not None:
                            if framework_name in ('tensorflow', 'keras'):
                                if not args.skip_train or args.load_weights_only:
                                    model.load_weights(args.pretrained_model)
                            elif framework_name in ('pytorch', 'torch'):
                                model.load_state_dict(torch.load(args.pretrained_model, weights_only=True))
                            else:
                                raise NotImplementedError("Invalid DNN framework is specified. {framework_name=}")

                        for key, item in hyperparameters.items():
                            print(f"{key.replace('_', ' ').capitalize()}: {item}")
                    except Exception as e:
                        raise NotImplementedError(f'The model {model_name} is not implemented enough yet: {e}')

                    if framework_name in ('tensorflow', 'keras') and IS_KERAS_VERSION_GE_3 and args.keras_no_jit:
                        model.jit_compile=False

                    history = None
                    if args.skip_train:
                        best_model_path = None
                        history = None
                    else:
                        #--------------------------------------------------------------#
                        # Training
                        #--------------------------------------------------------------#
                        try:
                            # Train and evaluate the current model on the dataset. Save the trained models and histories
                            # NOTE: extra_callbacks is Keras-only. PyTorch training path does not support this.
                            extra_callbacks = mod.get_extra_callbacks(model, hyperparameters) if hasattr(mod, 'get_extra_callbacks') else []
                            model, history, best_model_path = evaluate_model(model, X_train, y_train, X_val, y_val,
                                                            early_stopping_patience=early_stopping_patience,
                                                            boot_strap_epochs = args.boot_strap_epochs,
                                                            _epochs=epochs, _save_name=save_name, _log_dir=log_dir,
                                                            shuffle_on_train = shuffle_on_train,
                                                            batch_size = batch_size, no_weight = not clw,
                                                            lr_magnif_on_plateau = args.lr_magnif_on_plateau,
                                                            reduce_lr_on_plateau_patience=reduce_lr_on_plateau_patience,
                                                            show_epoch_time_detail = args.show_epoch_time_detail,
                                                            framework_name=framework_name,
                                                            extra_callbacks=extra_callbacks)


                            print('###############################################################################')
                        except Exception as e:
                            raise e

                        #--------------------------------------------------------------#

                    # **************** Time to summarize the model's performance ****************
                    report.write(f"{model_name} Model : {datetime.now()}\n")
                    # Training History
                    if history is not None:
                        report.write(f"Model History \n{pd.DataFrame(history.history)}\n\n")

                    model_summary = ''
                    if framework_name in ('tensorflow', 'keras'):
                        model_str = []
                        model.summary(print_fn=lambda x: model_str.append(x))
                        model_summary = "\n".join(model_str)
                    elif framework_name in ('pytorch', 'torch'):
                        from torchinfo import summary
                        # torchinfo.summary with device=None or device=torch.device('cuda') consumes 
                        # twice cuda memory with the model.
                        model_summary = str(summary(model, input_shape, verbose=0, device=torch.device('cpu')))
                        model.cuda()

                    report.write(model_summary)
                    report.write('\n\n')
                    report.write("+++Hyperparameters+++\n")
                    report.write(f"Number of Epochs: {epochs}\n")
                    report.write(f"Batch Size: {batch_size}\n")

                    for key, item in hyperparameters.items():
                        report.write(f"{key.replace('_', ' ').capitalize()}: {item}\n")

                    best_model_weight_path = None
                    best_score = None
                    best_predictions = None
                    for model_type in ["last_model", "best_model"]:
                        if model_type == 'best_model':
                            if best_model_path is None:
                                continue

                            if framework_name in ('tensorflow', 'keras'):
                                model.load_weights(best_model_path) 
                            elif framework_name in ('pytorch', 'torch'):
                                model.load_state_dict(torch.load(best_model_path, weights_only=True))
                            else:
                                raise NotImplementedError("Invalid DNN framework is specified. {framework_name=}")

                        print('###############################################################################')
                        print(model_type)
                        print('###############################################################################')

                        if framework_name in ('tensorflow', 'keras'):
                            # .keras model is faster than .h5 on keras3. (on Keras2, .h5 is better)
                            _save_model_path = os.path.abspath(os.path.join('trained_models', dataset, f"{file_prefix}_{model_type}.{'keras' if IS_KERAS_VERSION_GE_3 else 'h5'}")) # h5 is fast in keras2
                        elif framework_name in ('pytorch', 'torch'):
                            _save_model_path = os.path.abspath(os.path.join('trained_models', dataset, f"{file_prefix}_{model_type}.pkl"))
                        else:
                            raise NotImplementedError("Invalid DNN framework is specified. {framework_name=}")

                        #--------------------------------------------------------------#
                        # save trained model and get scores
                        #--------------------------------------------------------------#
                        if framework_name in ('tensorflow', 'keras'):
                            if not args.skip_train:
                                model.save(_save_model_path) 

                            # Results for each model
                            train_scores = model.evaluate(X_train, y_train, verbose=0)
                            train_pred_probs = model.predict(X_train, verbose=0)
                            train_mf1 = f1_score(
                                y_train.argmax(1),
                                train_pred_probs.argmax(1),
                                average="macro",
                                labels=list(range(n_classes)),
                                zero_division=0,
                            )
                            val_scores = model.evaluate(X_val, y_val, verbose=1)
                            val_pred_probs = model.predict(X_val)
                            tr_taus, _, _ = optimize_thresholds_coordinate_descent(
                                       val_pred_probs, 
                                       y_val,
                                       num_classes=val_pred_probs.shape[1])
                            val_mf1, val_predictions = evaluate_with_thresholds(val_pred_probs, y_val, tr_taus)
                            orig_val_mf1 = f1_score(
                                y_val.argmax(1),
                                val_pred_probs.argmax(1),
                                average="macro",
                                labels=list(range(n_classes)),
                                zero_division=0,
                            )
                            print(f"train mf1: {train_mf1:.4f} (loss: {train_scores[0]:.4f})")
                            print(f"original val mf1: {orig_val_mf1}")
                            print(f"optimized val mf1: {val_mf1}")
                            print("Val confusion matrix:")
                            cm = confusion_matrix(y_val.argmax(axis=1), val_predictions, labels=np.arange(n_classes))
                            print(cm)
                            scores = model.evaluate(X_test, y_test, verbose=1)
                            test_pred_probs = model.predict(X_test)
                            predictions = predict_with_thresholds(test_pred_probs, tr_taus)
                            orig_test_mf1 = f1_score(
                                y_test.argmax(1),
                                test_pred_probs.argmax(1),
                                average="macro",
                                labels=list(range(n_classes)),
                                zero_division=0,
                            )
                            print(f"original test mf1: {orig_test_mf1}")
                        elif framework_name in ('pytorch', 'torch'):
                            if not args.skip_train:
                                torch.save(model.state_dict(), _save_model_path) 

                            from torch_utils import calc_loss_acc_output
                            model.eval()  # noqa: eval is torch's inference mode, not Python eval()
                            loss_function = model.get_loss_function()
                            loss_train, acc_train, train_preds = calc_loss_acc_output(model, loss_function, X_train, y_train, batch_size=batch_size)
                            train_scores = [loss_train, acc_train]
                            train_mf1 = f1_score(
                                y_train.argmax(1), train_preds,
                                average="macro", labels=list(range(n_classes)), zero_division=0,
                            )
                            loss_val, acc_val, val_predictions = calc_loss_acc_output(model, loss_function, X_val, y_val)
                            loss_test, acc_test, predictions = calc_loss_acc_output(model, loss_function, X_test, y_test)
                            print(f"train mf1: {train_mf1:.4f} (loss: {loss_train:.4f})")

                            # TODO implement tau based post mf1 optimization

                            model.train()
                            val_scores = [loss_val, acc_val]
                            scores = [loss_test, acc_test]

                        else:
                            raise NotImplementedError("Invalid DNN framework is specified. {framework_name=}")
                        #--------------------------------------------------------------#

                        report.write('###############################################################################\n')
                        report.write(model_type)
                        report.write('###############################################################################\n')

                        report.write('\n\n')
                        report.write(f"Train MF1: {train_mf1}\n")
                        report.write(f"Train Loss: {train_scores[0]}\n")
                        report.write(f"Test Accuracy: {scores[1] * 100}\n")
                        report.write(f"Test Loss: {scores[0]}\n")
                        report.write('\n\n\n')

                        classificationReport = classification_report(y_test.argmax(1), predictions,
                                                                     labels=np.arange(n_classes), 
                                                                     target_names=labels,
                                                                     digits=4,
                                                                     )
                    
                        print(classificationReport)
                        report.write(f"Classification Report\n{classificationReport}\n\n\n")

                        print("Confusion Matrix:")
                        cm = confusion_matrix(y_test.argmax(axis=1), predictions, labels=np.arange(n_classes))
                        print(cm)
                        report.write(f"Confusion Matrix\n{cm}\n\n\n")

                        print("Normalised Confusion Matrix: True")
                        normalised_confusion_matrix = np.around(confusion_matrix(y_test.argmax(axis=1),
                                                                                 predictions,
                                                                                 labels=np.arange(n_classes),
                                                                                 normalize='true') * 100, decimals=2)
                        print(normalised_confusion_matrix)
                        normalised_confusion_matrix_df = pd.DataFrame(normalised_confusion_matrix, index=labels, columns=labels)
                        report.write(f"Normalised Confusion Matrix: True\n{normalised_confusion_matrix_df}\n\n\n")

                        val_clr = classification_report(y_val.argmax(1), val_predictions,
                                                    labels=np.unique(y_val.argmax(1)), output_dict=True, zero_division=0.0)

                        clr = classification_report(y_test.argmax(1), predictions,
                                                    labels=np.unique(y_test.argmax(1)), output_dict=True, zero_division=0.0)

                        pass_score = {
                                'mf1': clr['macro avg']['f1-score'], 
                                'wf1': clr['weighted avg']['f1-score'],
                                'acc': scores[1],
                                'loss': scores[0],
                                'val_mf1': val_clr['macro avg']['f1-score'], 
                                'val_wf1': val_clr['weighted avg']['f1-score'],
                                'val_acc': val_scores[1],
                                'val_loss': val_scores[0]}

                        if best_model_weight_path is None or best_score[args.best_selection_metrics] < pass_score[args.best_selection_metrics]:
                            best_score = pass_score
                            best_model_weight_path = _save_model_path
                            best_predictions = predictions

                    # Delete training checkpoint (redundant with best_model) and save winner
                    if not args.skip_train:
                        if os.path.exists(save_name):
                            os.remove(save_name)
                        if best_model_weight_path:
                            import shutil
                            winner_ext = os.path.splitext(best_model_weight_path)[1].lstrip('.')
                            winner_path = os.path.abspath(os.path.join(
                                'trained_models', dataset, f"{file_prefix}_winner_model.{winner_ext}"))
                            shutil.copy2(best_model_weight_path, winner_path)
                            print(f"[model_save] Winner: {winner_path} (from {os.path.basename(best_model_weight_path)})")

                    text = f"Finished working on: {model_name} at: {datetime.now()} -> {time() - start}"
                    print(text)
                    report.write(f"{text}\n\n")

                    if not args.optuna:
                        total_prediction.append(best_predictions)
                        total_true.append(y_test.argmax(axis=1))

                    if model is not None:
                        del model

                    if framework_name in ('tensorflow', 'keras'):
                        keras.backend.clear_session()
                    elif framework_name in ('pytorch', 'torch'):
                        torch.cuda.empty_cache()
                    else:
                        raise NotImplementedError("Invalid DNN framework is specified. {framework_name=}")
                    gc.collect()


                    objective_values = [best_score['mf1'], best_score['val_mf1']]
                    try:
                        objective_values = mod.get_optim_optional_objective_values(objective_values, best_predictions, y_test.argmax(axis=1), dataset, hyperparameters)
                    except AttributeError:
                        pass
                    #except TypeError as e:
                    #    pass

                    print(f"OBJECTIVE_OUTPUT: {objective_values}")

                    if args.write_result_json:
                        if len(datasets) > 1:
                            print("WARNING: --write_result_json with multiple datasets is not supported; skipping JSON write", file=sys.stderr)
                        else:
                            import json
                            result_path = Path(args.write_result_json)
                            result_path.parent.mkdir(parents=True, exist_ok=True)
                            result_data = {
                                "objective_values": [float(v) for v in objective_values],
                                "config_overrides": args.config_overrides,
                                "state": "COMPLETE",
                            }
                            with open(result_path, 'w') as f:
                                json.dump(result_data, f, indent=2)

                    return objective_values


        if args.optuna:

            if args.optuna_predefine_params_N != 0:
                N = args.optuna_predefine_params_N
                if N < 0:
                    N = args.optuna_nsga_ii_population_size

                # エリート注入
                elite_injected = 0
                if args.optuna_elite_max > 0:
                    try:
                        elite_candidates = mod.get_elite_trials_for_injection(
                            study, dataset, max_n=args.optuna_elite_max
                        )
                        if elite_candidates:
                            sampler = study.sampler
                            if hasattr(sampler, '_GENERATION_KEY'):
                                gen_key = sampler._GENERATION_KEY
                            elif hasattr(sampler, '_get_generation_key'):
                                gen_key = sampler._get_generation_key()
                            else:
                                gen_key = "nsga2:generation"

                            completed = [t for t in study.trials
                                         if t.state == optuna.trial.TrialState.COMPLETE]
                            max_gen = max((t.system_attrs.get(gen_key, -1) for t in completed), default=-1)
                            max_gen_count = sum(1 for t in completed
                                                if t.system_attrs.get(gen_key, -1) == max_gen)
                            population_size = args.optuna_nsga_ii_population_size
                            target_gen = max_gen + 1 if max_gen_count >= population_size else max_gen

                            for elite_t in elite_candidates:
                                study.add_trial(
                                    optuna.trial.create_trial(
                                        params=elite_t.params,
                                        distributions=elite_t.distributions,
                                        values=elite_t.values,
                                        state=optuna.trial.TrialState.COMPLETE,
                                        system_attrs={gen_key: target_gen},
                                        user_attrs={"elite_injected": True},
                                    )
                                )
                                elite_injected += 1
                            print(f"Injected {elite_injected} elite trials into population "
                                  f"(generation={target_gen})")
                    except AttributeError:
                        pass

                N = max(0, N - elite_injected)

                for i in range(N):
                    trial = study.ask()
                    mod.get_optim_config(dataset, trial, lr_magnif=lr_magnif)

                    filename = f"{study.study_name}__{trial.number:06d}.json"
                    path = Path(args.optuna_predefined_trials_dir) / filename
                    optuna_utils.save_predefined_params_from_trial(path, trial, study_name=study.study_name)

            elif args.optuna_run_a_predefined_trial:
                optuna_utils.run_predefined_trial(
                    args.optuna_run_a_predefined_trial,
                    objective,
                    invalid_dir=args.optuna_invalid_predefined_trials_dir,
                    running_dir=args.optuna_running_predefined_trials_dir,
                    finished_dir=args.optuna_finished_predefined_trials_dir,
                )
            elif args.optuna_tell_predefined_trial_results:
                optuna_utils.commit_finished_results_to_optuna_dbs(
                    args.optuna_finished_predefined_trials_dir,
                    committed_dir=args.optuna_committed_results_dir,
                    num_seeds=args.optuna_num_seeds,
                )
            else:
                study.optimize(objective, n_trials=args.optuna_num_of_trial)
                    
            # TODO add best scors for total_prediction and total_true to support optuna optim for losocv, etc.
            # but is it necessary?
        else:
            objective(None)

    except Exception as ex:
        print("Caught an exception: ", ex)
        import traceback
        pyver = sys.version_info
        if pyver.major >=3 and pyver.minor >= 10: 
            print("".join(traceback.format_exception(ex))) # for 3.10
        else:
            print("".join(traceback.format_exception(None, ex, ex.__traceback__)))
        continue

    print('**Finished**')

if not args.optuna and len(datasets) > 1:
    total_report_name = os.path.join('reports', dataset_origin, f"{training_id}_{model_name}_total_report.txt")
    os.makedirs(os.path.dirname(total_report_name), exist_ok=True)

    total_prediction = np.concatenate(total_prediction)
    total_true = np.concatenate(total_true)
    with open(total_report_name, "w") as report:

        classificationReport = classification_report(total_true, total_prediction,
                                                     labels=np.arange(n_classes),
                                                     target_names=labels,
                                                     digits=4,
                                                     )

        print(classificationReport)
        report.write(f"Classification Report\n{classificationReport}\n\n\n")

        print("Confusion Matrix:")
        cm = confusion_matrix(total_true, total_prediction, labels=np.arange(n_classes))
        print(cm)
        report.write(f"Confusion Matrix\n{cm}\n\n\n")

        print("Normalised Confusion Matrix: True")
        normalised_confusion_matrix = np.around(confusion_matrix(total_true,
                                                                 total_prediction,
                                                                 labels=np.arange(n_classes),
                                                                 normalize='true') * 100, decimals=2)
        print(normalised_confusion_matrix)
        normalised_confusion_matrix_df = pd.DataFrame(normalised_confusion_matrix, index=labels, columns=labels)
        report.write(f"Normalised Confusion Matrix: True\n{normalised_confusion_matrix_df}\n\n\n")


