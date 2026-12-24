import os
import re
import gc

import pickle
import h5py
import numpy as np
import pandas as pd
import sklearn.model_selection
from .utils import interp_nans, to_categorical
from .utils import parse_suffix_options as _parse_suffix_options


class DataReader:
    _source_hz = None  # Subclasses define this (sampling rate in Hz)
    _sensor_metadata = None  # Subclasses define this

    def __init__(self, dataset, dataset_origin, win_size, data_cols,
            dataset_path=None, sensor_ids = None, 
            use_np_cache = False # for big dataset
            ):
        self.dataset = dataset
        self.dataset_origin = dataset_origin

        self._normal_split_dataset_name = [self.dataset_origin]

        if dataset_path is None:
            self.datapath = os.path.join('dataset', dataset_origin) 
        else:
            self.datapath = dataset_path

        self._sensor_ids = sensor_ids
        self._id_to_label = None
        self._X_train = None
        self._y_train = None
        self._X_valid = None
        self._y_valid = None
        self._X_test  = None
        self._y_test  = None
        self._train = None
        self._validation = None
        self._test = None
        self._win_size = win_size
        self._data = {'X': None, 'y': None, 'id': None}
        self._cols = data_cols
        self._use_np_cache = use_np_cache
        self._ratio = None

        self._with_sid = False
        self._separation_target_sensor_ids = None
        self._combination_target_sensor_ids = None
        self._mask_train = None
        self._mask_valid = None
        self._mask_test = None

        self.init_params_dependig_on_dataest()

        if not dataset.startswith(self.dataset_origin):
            raise ValueError(f"Invalid dataset name: {self.dataset}")

        if self._use_np_cache and self.check_np_cache():
            self.load_np_cache()
        else:
            if self.is_cached():
                self.load_data()
            else:
                self.read_data()
                self.save_data()

            self._apply_resample_if_needed()

            self.parse_and_run_data_split_rule()

            if self._use_np_cache:
                self.save_np_cache()


    def read_data(self):
        raise NotImplementedError('Must be implemented')


    def is_cached(self):
        return os.path.exists(os.path.join(self.datapath, f'{self.dataset_origin}.h5'))


    def load_data(self):
        with h5py.File(os.path.join(self.datapath, f'{self.dataset_origin}.h5'), 'r') as f:
            self._data = {}
            self._data['X'] = np.array(f['X'])
            self._data['y'] = np.array(f['y'])
            self._data['id'] = np.array(f['id'])


    def save_data(self):
        with h5py.File(os.path.join(self.datapath, f'{self.dataset_origin}.h5'), mode='w') as f:
            f.create_dataset('X', data=self._data['X'])
            f.create_dataset('y', data=self._data['y'])
            f.create_dataset('id', data=self._data['id'])


    def check_np_cache(self):
        if self.dataset == self.dataset_origin:
            return False

        cache_dir = os.path.join(self.datapath, 'np_cache')
        npz = os.path.exists(os.path.join(cache_dir, f'{self.dataset}.npz'))
        i2l = os.path.exists(os.path.join(cache_dir, f'{self.dataset}.id_to_label.pkl'))
        # sensor_ids cache required for sensor_layout() correctness
        sids = os.path.exists(os.path.join(cache_dir, f'{self.dataset}.sensor_ids.pkl'))
        return npz & i2l & sids


    def load_np_cache(self):
        cache_dir = os.path.join(self.datapath, 'np_cache')
        npf = np.load(os.path.join(cache_dir, f'{self.dataset}.npz'))
        self._X_train = npf['X_train']
        self._X_valid = npf['X_valid']
        self._X_test  = npf['X_test']
        self._y_train = npf['y_train']
        self._y_valid = npf['y_valid']
        self._y_test  = npf['y_test']
        if 'mask_train' in npf:
            self._mask_train = npf['mask_train']
            self._mask_valid = npf['mask_valid']
            self._mask_test  = npf['mask_test']
        # Uses same serialization pattern as existing id_to_label (self-generated files only)
        self._id_to_label = pickle.load(open(os.path.join(cache_dir, f'{self.dataset}.id_to_label.pkl'), 'rb'))  # noqa: pickle used for self-generated cache
        self._sensor_ids = pickle.load(open(os.path.join(cache_dir, f'{self.dataset}.sensor_ids.pkl'), 'rb'))  # noqa: pickle used for self-generated cache


    def save_np_cache(self):
        cache_dir = os.path.join(self.datapath, 'np_cache')
        os.makedirs(cache_dir, exist_ok=True)
        save_kwargs = dict(
                X_train=self._X_train,
                X_valid=self._X_valid,
                X_test=self._X_test,
                y_train=self._y_train,
                y_valid=self._y_valid,
                y_test=self._y_test)
        if self._mask_train is not None:
            save_kwargs['mask_train'] = self._mask_train
            save_kwargs['mask_valid'] = self._mask_valid
            save_kwargs['mask_test']  = self._mask_test
        np.savez_compressed(os.path.join(cache_dir, f'{self.dataset}.npz'), **save_kwargs)
        pickle.dump(self.id_to_label, open(os.path.join(cache_dir, f'{self.dataset}.id_to_label.pkl'), 'wb'))  # noqa: pickle
        pickle.dump(self._sensor_ids, open(os.path.join(cache_dir, f'{self.dataset}.sensor_ids.pkl'), 'wb'))  # noqa: pickle


    def gen_ispl_style_set(self):
        return self.X_train, self.y_train, self.X_valid, self.y_valid, self.X_test, self.y_test, self.id_to_label, self.n_classes,

    def sensor_layout(self, sensor_id=None):
        """Return sensor layout reflecting current suffix state.

        Call AFTER split()/gen_ispl_style_set().
        Returns: list of dicts, or None if _sensor_metadata undefined.

        For separation mode, sensor_id selects which sensor's layout to return.
        Default (None) returns the first sensor in _separation_target_sensor_ids.
        """
        if self._sensor_metadata is None:
            return None

        # Determine active sensor_ids
        if self._separation_target_sensor_ids is not None:
            if sensor_id is not None:
                if sensor_id not in self._separation_target_sensor_ids:
                    raise ValueError(
                        f"sensor_id {sensor_id} not in separation targets {self._separation_target_sensor_ids}")
                active_sids = [sensor_id]
            else:
                active_sids = [self._separation_target_sensor_ids[0]]
        elif self._combination_target_sensor_ids is not None:
            active_sids = self._combination_target_sensor_ids
        else:
            active_sids = list(self._sensor_metadata.keys())

        # col_filter may have changed _sensor_ids
        if self._sensor_ids is not None:
            actual_sids = set(self._sensor_ids)
            active_sids = [sid for sid in active_sids if sid in actual_sids]

        # Filter + recalculate col_start/col_end with partial removal guard
        # Iterate in _sensor_ids order (preserves actual column layout)
        seen = []
        if self._sensor_ids is not None:
            for s in self._sensor_ids:
                if s not in seen:
                    seen.append(s)
        else:
            seen = sorted(self._sensor_metadata.keys())

        layout = []
        col_offset = 0
        for sid in seen:
            if sid not in self._sensor_metadata:
                continue
            meta = self._sensor_metadata[sid]
            if sid not in active_sids:
                continue

            # Guard: partial col_filter within a sensor is not supported
            expected_axes = sum(ch_axes for _, ch_axes in meta['channels'])
            actual_axes = sum(1 for s in self._sensor_ids if s == sid) if self._sensor_ids else expected_axes
            if expected_axes != actual_axes:
                raise NotImplementedError(
                    f"Partial col_filter for sensor {sid}: "
                    f"expected {expected_axes} axes, got {actual_axes}. "
                    f"sensor_layout() does not support partial column removal within a sensor.")

            channels = []
            for ch_type, ch_axes in meta['channels']:
                channels.append({
                    'type': ch_type,
                    'axes': ch_axes,
                    'col_start': col_offset,
                    'col_end': col_offset + ch_axes,
                })
                col_offset += ch_axes
            layout.append({
                'sensor_id': sid,
                'location': meta['location'],
                'channels': channels,
            })
        return layout

    def _resample_data(self, target_hz, target_win):
        """Resample windowed _data['X'] from _source_hz to target_hz, pad/trim to target_win.

        Creates _data['mask'] (N, target_win) float32: 1=data, 0=zero-pad.
        """
        from math import gcd
        from scipy.signal import resample_poly

        source_hz = self._source_hz
        if source_hz is None:
            raise ValueError(f"_source_hz not defined for {self.__class__.__name__}")

        X = self._data['X']  # (N, source_win, C)
        N, source_win, C = X.shape
        orig_dtype = X.dtype

        if source_hz != target_hz:
            g = gcd(target_hz, source_hz)
            up = target_hz // g
            down = source_hz // g
            X = resample_poly(X, up, down, axis=1)

        resampled_len = X.shape[1]

        if resampled_len < target_win:
            X = np.pad(X, ((0, 0), (0, target_win - resampled_len), (0, 0)))
            mask = np.zeros((N, target_win), dtype=np.float32)
            mask[:, :resampled_len] = 1.0
        elif resampled_len > target_win:
            print(f"[WARNING] Resampled length {resampled_len} > target_win {target_win}, trimming.")
            X = X[:, :target_win, :]
            mask = np.ones((N, target_win), dtype=np.float32)
        else:
            mask = np.ones((N, target_win), dtype=np.float32)

        self._data['X'] = X.astype(orig_dtype)
        self._data['mask'] = mask
        self._win_size = target_win


    def _apply_resample_if_needed(self):
        """Check resample suffix and apply resampling with h5 cache."""
        _, flags = self.parse_suffix_options()
        if not flags.get('is_resample'):
            return

        target_hz = flags['resample_hz']
        target_win = flags['resample_win']

        cache_path = os.path.join(
            self.datapath, f'{self.dataset_origin}_resample_{target_hz}_{target_win}.h5')

        if os.path.exists(cache_path):
            print(f"Loading resampled cache: {cache_path}")
            with h5py.File(cache_path, 'r') as f:
                self._data['X'] = np.array(f['X'])
                self._data['y'] = np.array(f['y'])
                self._data['id'] = np.array(f['id'])
                self._data['mask'] = np.array(f['mask'])
            self._win_size = self._data['X'].shape[1]
        else:
            print(f"Resampling: {self._source_hz}Hz -> {target_hz}Hz, win {self._win_size} -> {target_win}")
            self._resample_data(target_hz, target_win)
            print(f"Saving resampled cache: {cache_path}")
            with h5py.File(cache_path, mode='w') as f:
                f.create_dataset('X', data=self._data['X'])
                f.create_dataset('y', data=self._data['y'])
                f.create_dataset('id', data=self._data['id'])
                f.create_dataset('mask', data=self._data['mask'])


    def split_data(self, ids, label_map, col_filter = None):
        label_to_id = {x[0]: i for i, x in enumerate(label_map)}
        self._id_to_label = [x[1] for x in label_map]

        _label_filter = np.isin(self._data['y'], list(label_to_id.keys())).ravel()

        _y = [label_to_id[y] for y in self._data['y'][_label_filter]] # copy, but small
        _y = to_categorical(np.asarray(_y, dtype=int), self.n_classes)

        _f_train = np.isin(self._data['id'], ids['train']).ravel()
        _f_valid = np.isin(self._data['id'], ids['validation']).ravel()
        _f_test = np.isin(self._data['id'], ids['test']).ravel()

        _id = self._data['id'][_label_filter]
        _y_f_train = np.isin(_id, ids['train']).ravel()
        _y_f_valid = np.isin(_id, ids['validation']).ravel()
        _y_f_test =  np.isin(_id, ids['test']).ravel()

        _X_f_train = np.logical_and(_label_filter, _f_train)
        _X_f_valid = np.logical_and(_label_filter, _f_valid)
        _X_f_test = np.logical_and(_label_filter, _f_test)

        # these big copies sometime are caused for memory size issues
        if col_filter is not None:
            self._data['X'] = self._data['X'][:,:,col_filter]
            self._sensor_ids = [self._sensor_ids[i] for i in range(len(col_filter)) if col_filter[i]]

        # these big copies sometime are caused for memory size issues
        self._X_train = self._data['X'][_X_f_train] # copy
        self._X_valid = self._data['X'][_X_f_valid] # copy
        self._X_test =  self._data['X'][_X_f_test] # copy

        self._y_train = _y[_y_f_train] # copy, but small
        self._y_valid = _y[_y_f_valid] # copy, but small
        self._y_test =  _y[_y_f_test] # copy, but small

        _mask = self._data.get('mask')
        if _mask is not None:
            self._mask_train = _mask[_X_f_train]
            self._mask_valid = _mask[_X_f_valid]
            self._mask_test  = _mask[_X_f_test]

        if self._ratio is not None:
            print("[WARNING] Ratio option is specified. The train/valid/test splits are changed from normal one.")
            _X = np.concatenate([self._X_train, self._X_valid, self._X_test], axis=0)
            _y = np.concatenate([self._y_train, self._y_valid, self._y_test], axis=0)

            r_train, r_valid, r_test = self._ratio
            total_ratio = r_train + r_valid + r_test
            r_train /= total_ratio
            r_valid /= total_ratio
            r_test /= total_ratio

            ix = np.arange(_X.shape[0])
            ix_train, ix_test = sklearn.model_selection.train_test_split(ix, test_size = r_test, random_state=42)
            ix_train, ix_valid= sklearn.model_selection.train_test_split(ix_train, test_size = r_valid/(r_train + r_valid), random_state=42)

            self._X_train = _X[ix_train]
            self._X_valid = _X[ix_valid]
            self._X_test = _X[ix_test]
            self._y_train = _y[ix_train]
            self._y_valid = _y[ix_valid]
            self._y_test = _y[ix_test]

            if self._mask_train is not None:
                _m = np.concatenate([self._mask_train, self._mask_valid, self._mask_test], axis=0)
                self._mask_train = _m[ix_train]
                self._mask_valid = _m[ix_valid]
                self._mask_test = _m[ix_test]

        self.handling_separation_sensor_settings()
        self.handling_combination_sensor_settings()


    def handling_combination_sensor_settings(self):
        if self._combination_target_sensor_ids is not None:
            valid_imu_ids = set(self._sensor_ids)
            invalid_imu_ids = [ix for ix in self._combination_target_sensor_ids if ix not in valid_imu_ids]
            if len(invalid_imu_ids) != 0:
                raise ValueError(f"Invalid sensor id(s): {invalid_imu_ids}; valid sensor ids = {valid_imu_ids}")

            _filter = np.isin(self._sensor_ids, self._combination_target_sensor_ids).ravel()
            self._X_train = self._X_train[:,:,_filter]
            self._X_valid = self._X_valid[:,:,_filter]
            self._X_test = self._X_test[:,:,_filter]

            self._sensor_ids = [s for s in self._sensor_ids if s in self._combination_target_sensor_ids]
            gc.collect()

            if self._with_sid:
                _ids = np.asarray(self._sensor_ids, dtype=self._X_train.dtype)[np.newaxis, np.newaxis, :]

                def _tmp(x):
                    __ids = np.repeat(_ids, x.shape[0], axis=0)
                    return np.concatenate([x, __ids], axis=1)

                self._X_train = _tmp(self._X_train)
                gc.collect()
                self._X_test = _tmp(self._X_test)
                gc.collect()
                self._X_valid = _tmp(self._X_valid)
                gc.collect()

                # Extend mask for the extra sid timestep (mark as valid data)
                if self._mask_train is not None:
                    def _extend_mask(m):
                        return np.concatenate([m, np.ones((m.shape[0], 1), dtype=m.dtype)], axis=1)
                    self._mask_train = _extend_mask(self._mask_train)
                    self._mask_valid = _extend_mask(self._mask_valid)
                    self._mask_test  = _extend_mask(self._mask_test)


    def handling_separation_sensor_settings(self):
        if self._separation_target_sensor_ids is not None:
            x_l = {'train': [], 'valid':[], 'test': []}
            valid_imu_ids = set(self._sensor_ids)
            invalid_imu_ids = [ix for ix in self._separation_target_sensor_ids if ix not in valid_imu_ids]
            if len(invalid_imu_ids) != 0:
                raise ValueError(f"Invalid sensor id(s): {invalid_imu_ids}")

            shapes = {}
            for mode in ('train', 'valid', 'test'):
                for sensor_id in self._separation_target_sensor_ids:
                    v = eval(f'self._X_{mode}[:, :, np.isin(self._sensor_ids, sensor_id).ravel()]')
                    if mode not in shapes:
                        shapes[mode] = v.shape
                    elif shapes[mode][-1] != v.shape[-1]:  # different sensor axis num
                        raise ValueError(f"number of columns is different on sensorn id: {sensor_id}, type: {mode}")
                    x_l[mode].append(v)

            self._X_train = np.vstack(x_l['train'])
            self._X_test = np.vstack(x_l['test'])
            self._X_valid = np.vstack(x_l['valid'])

            self._y_train = np.concatenate([self._y_train for _ in self._separation_target_sensor_ids], 0)
            self._y_test= np.concatenate([self._y_test for _ in self._separation_target_sensor_ids], 0)
            self._y_valid= np.concatenate([self._y_valid for _ in self._separation_target_sensor_ids], 0)

            if self._mask_train is not None:
                self._mask_train = np.concatenate([self._mask_train for _ in self._separation_target_sensor_ids], 0)
                self._mask_valid = np.concatenate([self._mask_valid for _ in self._separation_target_sensor_ids], 0)
                self._mask_test  = np.concatenate([self._mask_test  for _ in self._separation_target_sensor_ids], 0)

            if self._with_sid:
                def _tmp(x):
                    _ids = np.repeat(self._separation_target_sensor_ids, x.shape[0]//len(self._separation_target_sensor_ids))[:,np.newaxis, np.newaxis]
                    _ids = np.repeat(_ids, x.shape[1], axis=1)
                    return np.concatenate([x, _ids], -1)

                self._X_train = _tmp(self._X_train)
                gc.collect()
                self._X_test = _tmp(self._X_test)
                gc.collect()
                self._X_valid = _tmp(self._X_valid)
                gc.collect()


    def _read_data(self, loop_elements, read_file_func, label_col=-1, file_sep=" ", x_magnif=1, interpolate_limit=10, null_label=0, dtype='float64'):
        """

        Args:
            loop_elements: 
                used as 
                '''
                    for elem in loop_elements:
                        if len(elem) == 2:
                            user_id, filename = elem
                        elif len(elem) == 3:
                            user_id, filename, label_id = elem
                '''

                If the label_id is provided, identical label_id is used for all samples collected from the related file.
                If the label_id is not provided, a mode value of label_col is used for each samples.

            read_file_func: 
                args: filename
                return: pandas.DataFrame

            label_col: -1 or 1, default -1
        """ 
        data = []
        seg = []
        subject_ids = []
        labels = []
        label = None

        for elem in loop_elements:
            file_label = None
            if len(elem) == 2:
                i, filename = elem
            elif len(elem) == 3:
                i, filename, file_label = elem

            print(filename)
            df: pd.DataFrame = read_file_func(filename)
            df = df.iloc[:,self._cols]

            if file_label is not None:
                label_df = [file_label for _ in range(df.shape[0])]
            else:
                label_df = df.iloc[:, label_col].astype(int)

                if label_col == -1:
                    df = df.iloc[:, :-1].astype(dtype)
                elif label_col == 0:
                    #df = df.iloc[:, 1::].astype(float)
                    df = df.iloc[:, 1::].astype(dtype)

            
            df.interpolate(inplace=True, limit=interpolate_limit) # 13/64 hz = 0.2Hz
            if x_magnif != 1:
                df *= x_magnif

            seg = []
            for ix, cur_label in enumerate(label_df):
                if cur_label == null_label:
                    label = None
                    seg = []
                    continue

                if label is not None:
                    if label != cur_label: # change label
                        seg = []
                        label = cur_label
                else:
                    label = cur_label

                seg.append(ix)

                if len(seg) == self._win_size:
                    _sdf = df.iloc[seg,:]
                    if _sdf.isna().any(axis=None):
                        print(f"Warning: skip a segment include NaN. ({min(seg)}:{max(seg)+1}, label={label})")
                        continue

                    # accepted 
                    data.append(_sdf)
                    labels.append(label)
                    subject_ids.append(i)

                    seg = seg[int(len(seg)//2):] # stride = win_size/2

            # safe net for big dataset
            gc.collect()

        self._data = {}
        self._data['X'] = np.asarray(data, dtype=dtype)
        # safe net for big dataset
        gc.collect()
        self._data['y'] = np.asarray(labels, dtype=int)
        self._data['id'] = np.asarray(subject_ids)


    def init_params_dependig_on_dataest(self):
        # please implement it if necessary
        pass


    def parse_suffix_options(self):
        dataset_without_flags, flags = _parse_suffix_options(self.dataset, self.dataset_origin)

        def check_flag(opt):
            return f'is_{opt}' in flags and flags[f'is_{opt}']

        if check_flag('combination') and check_flag('separation'):
            raise ValueError(f'Only one of combination and separation suffix options can be set: {self.dataset}')

        elif (check_flag('combination') or check_flag('separation')) and self._sensor_ids is None:
            raise NotImplementedError(f"self._sensor_ids is still None with combination or separation option: {self.dataset}")

        elif check_flag('ratio') and check_flag('losocv'):
            raise ValueError(f'Only one of ratio and losocv suffix options can be set: {self.dataset}')

        return dataset_without_flags, flags


    def parse_and_run_data_split_rule(self):
        dataset, flags = self.parse_suffix_options()
        print(dataset)
        dataset_origin = self.dataset_origin

        def check_flag(opt):
            return f'is_{opt}' in flags and flags[f'is_{opt}']

        if check_flag('combination'):
            cmb_sids = flags['cmb_sids']
            if cmb_sids is None:
                cmb_sids = sorted(set(self._sensor_ids))
            self._combination_target_sensor_ids = cmb_sids
            self._with_sid = flags['cmb_with_sid']
        elif check_flag('separation'):
            sep_sids = flags['sep_sids']
            if sep_sids is None:
                # 'separation' without IDs = all sensors
                sep_sids = sorted(set(self._sensor_ids))
            self._separation_target_sensor_ids = sep_sids
            self._with_sid = flags['sep_with_sid']

        if check_flag('ratio'):
            self._ratio = (flags['train_ratio'], flags['valid_ratio'], flags['test_ratio'])

        if check_flag('losocv'):
            print('losocv')
            self.split_losocv(flags['losocv_n'])
        elif dataset in self._normal_split_dataset_name:
            self.split()
        else:
            raise ValueError(f'invalid dataset name: {dataset}')


    def split_losocv(self, n, label_map = None):
        raise NotImplementedError()


    def split(self, tr_val_ts_ids = None, label_map = None):
        """
            tr_val_ts_ids: a dict object like 
                {
                    'train': [i for i in range(1,27)],
                    'validation': [27, 28, 29, 30],
                    'test': [31, 32, 33, 34, 35, 36]
                }
            label_map: a list of label and description like
                [
                    (1, 'Walking'),
                    (2, 'Walking_Upstairs'),
                    (3, 'Walking_Downstairs'),
                    (4, 'Sitting'),
                    (5, 'Standing'),
                    (6, 'Laying')
                ]
        """ 
        raise NotImplementedError()


    @property
    def recommended_out_loss(self):
        return 'categorical_crossentropy'


    @property
    def recommended_out_activ(self):
        return 'softmax'


    @property
    def n_classes(self):
        return len(self._id_to_label) if self._id_to_label is not None else None


    @property
    def id_to_label(self):
        return self._id_to_label


    @property
    def input_shape(self):
        return (None,) + self._X_train.shape[1:]


    @property
    def X_train(self):
        return self._X_train


    @property
    def X_valid(self):
        return self._X_valid


    @property
    def X_test(self):
        return self._X_test


    @property
    def y_train(self):
        return self._y_train


    @property
    def y_valid(self):
        return self._y_valid


    @property
    def y_test(self):
        return self._y_test


    @property
    def mask_train(self):
        return self._mask_train


    @property
    def mask_valid(self):
        return self._mask_valid


    @property
    def mask_test(self):
        return self._mask_test
