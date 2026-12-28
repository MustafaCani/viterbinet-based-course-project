"""Lets the authors' SBRNN_TF.py, written for TensorFlow 1, run on TensorFlow 2.

Import this file before SBRNN_TF. It supplies the two functions of tf.contrib
that TensorFlow 2 no longer has. The authors' file itself stays unchanged.

Needs: pip install tensorflow tf_keras
"""
import os
import sys
import types

os.environ['TF_USE_LEGACY_KERAS'] = '1'      # the old LSTM cells need tf_keras
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()


def stack_bidirectional_dynamic_rnn(cells_fw, cells_bw, inputs, dtype=None,
                                    sequence_length=None):
    """Bidirectional layers. Each layer reads both outputs of the one below."""
    states_fw, states_bw = [], []
    with tf.variable_scope('stack_bidirectional_rnn'):
        for i, (cell_fw, cell_bw) in enumerate(zip(cells_fw, cells_bw)):
            with tf.variable_scope('cell_%d' % i):
                outputs, states = tf.nn.bidirectional_dynamic_rnn(
                    cell_fw, cell_bw, inputs, sequence_length=sequence_length,
                    dtype=dtype)
                inputs = tf.concat(outputs, 2)
            states_fw.append(states[0])
            states_bw.append(states[1])
    return inputs, tuple(states_fw), tuple(states_bw)


tf.contrib = types.SimpleNamespace(rnn=types.SimpleNamespace(
    LSTMCell=tf.nn.rnn_cell.LSTMCell,
    stack_bidirectional_dynamic_rnn=stack_bidirectional_dynamic_rnn))
sys.modules['tensorflow'] = tf               # what "import tensorflow" now gives
