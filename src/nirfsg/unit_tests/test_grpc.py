import numpy
import pytest
import session_pb2

from types import SimpleNamespace
from unittest.mock import MagicMock

import nirfsg._grpc_stub_interpreter as interpreter_module

grpc_types = interpreter_module.grpc_types

SESSION = session_pb2.Session(name='TestSession', id=42)


@pytest.fixture
def interpreter():
    interp = interpreter_module.GrpcStubInterpreter(SimpleNamespace(grpc_channel=MagicMock()))
    interp.set_session_handle(SESSION)
    interp._client = MagicMock()
    interp._client.WriteArbWaveformComplexF64InterleavedIQ.return_value = grpc_types.WriteArbWaveformComplexF64InterleavedIQResponse(status=0)
    interp._client.WriteArbWaveformComplexF32InterleavedIQ.return_value = grpc_types.WriteArbWaveformComplexF32InterleavedIQResponse(status=0)
    return interp


class TestInterleavedIQWrite:
    def test_write_f64_sends_interleaved_doubles(self, interpreter):
        waveform = numpy.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=numpy.complex128)

        interpreter.write_arb_waveform_complex_f64('wfm', waveform, False)

        interpreter._client.WriteArbWaveformComplexF64.assert_not_called()
        request = interpreter._client.WriteArbWaveformComplexF64InterleavedIQ.call_args.args[0]
        assert list(request.wfm_data) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        assert request.waveform_name == 'wfm'
        assert request.more_data_pending is False

    def test_write_f32_sends_interleaved_floats(self, interpreter):
        waveform = numpy.array([1.5 - 2.5j, -3.5 + 4.5j], dtype=numpy.complex64)

        interpreter.write_arb_waveform_complex_f32('wfm', waveform, True)

        interpreter._client.WriteArbWaveformComplexF32.assert_not_called()
        request = interpreter._client.WriteArbWaveformComplexF32InterleavedIQ.call_args.args[0]
        assert list(request.wfm_data) == [1.5, -2.5, -3.5, 4.5]
        assert request.more_data_pending is True

    def test_write_f64_flattens_multidimensional_and_non_contiguous_input(self, interpreter):
        base = numpy.arange(8, dtype=numpy.float64).view(numpy.complex128).reshape(2, 2)
        non_contiguous = base.T

        interpreter.write_arb_waveform_complex_f64('wfm', non_contiguous, False)

        request = interpreter._client.WriteArbWaveformComplexF64InterleavedIQ.call_args.args[0]
        expected = numpy.ascontiguousarray(non_contiguous).ravel()
        assert list(request.wfm_data) == [v for c in expected for v in (c.real, c.imag)]

    def test_write_f64_does_not_modify_caller_array(self, interpreter):
        waveform = numpy.array([1 + 2j, 3 + 4j], dtype=numpy.complex128)

        interpreter.write_arb_waveform_complex_f64('wfm', waveform, False)

        assert waveform.dtype == numpy.complex128
        assert waveform.tolist() == [1 + 2j, 3 + 4j]

    def test_write_i16_stays_on_legacy_rpc(self, interpreter):
        interpreter._client.WriteArbWaveformComplexI16.return_value = grpc_types.WriteArbWaveformComplexI16Response(status=0)
        waveform = numpy.array([1, 2, 3, 4], dtype=numpy.int16)

        interpreter.write_arb_waveform_complex_i16('wfm', waveform)

        request = interpreter._client.WriteArbWaveformComplexI16.call_args.args[0]
        assert [(c.real, c.imaginary) for c in request.wfm_data] == [(1, 2), (3, 4)]

    def test_create_deembedding_table_stays_on_legacy_rpc(self, interpreter):
        interpreter._client.CreateDeembeddingSparameterTableArray.return_value = grpc_types.CreateDeembeddingSparameterTableArrayResponse(status=0)
        sparameters = numpy.array([1 + 1j, 2 + 2j, 3 + 3j, 4 + 4j], dtype=numpy.complex128)

        interpreter.create_deembedding_sparameter_table_array(
            'port', 'table', numpy.array([1.0e9]), sparameters, 2, interpreter_module.enums.SparameterOrientation.PORT1_TOWARDS_DUT)

        request = interpreter._client.CreateDeembeddingSparameterTableArray.call_args.args[0]
        assert [(c.real, c.imaginary) for c in request.sparameter_table] == [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0)]
