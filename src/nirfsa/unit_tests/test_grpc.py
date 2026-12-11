import numpy
import pytest
import session_pb2

from types import SimpleNamespace
from unittest.mock import MagicMock

import nirfsa._grpc_stub_interpreter as interpreter_module

grpc_types = interpreter_module.grpc_types
grpc_complex_types = interpreter_module.grpc_complex_types

SESSION = session_pb2.Session(name='TestSession', id=42)


def _wfm_info(actual_samples):
    return grpc_types.WaveformInfo(
        absolute_initial_x=1.0,
        relative_initial_x=2.0,
        x_increment=0.5,
        actual_samples=actual_samples,
        offset=0.0,
        gain=1.0,
    )


@pytest.fixture
def interpreter():
    interp = interpreter_module.GrpcStubInterpreter(SimpleNamespace(grpc_channel=MagicMock()))
    interp.set_session_handle(SESSION)
    interp._client = MagicMock()
    return interp


class TestInterleavedIQFetchAndRead:
    @pytest.mark.parametrize('rpc, method, float_dtype, complex_dtype', [
        ('FetchIQSingleRecordComplexF64InterleavedIQ', 'fetch_iq_single_record_complex_f64', numpy.float64, numpy.complex128),
        ('FetchIQSingleRecordComplexF32InterleavedIQ', 'fetch_iq_single_record_complex_f32', numpy.float32, numpy.complex64),
    ])
    def test_fetch_single_record(self, interpreter, rpc, method, float_dtype, complex_dtype):
        response_type = getattr(grpc_types, rpc + 'Response')
        getattr(interpreter._client, rpc).return_value = response_type(
            status=0, data=[1.0, 2.0, 3.0, 4.0], wfm_info=_wfm_info(2))
        iq_data_array = numpy.zeros(2, dtype=complex_dtype)

        info = getattr(interpreter, method)('0', 3, iq_data_array, 10.0)

        assert iq_data_array.dtype == complex_dtype
        assert iq_data_array.tolist() == [1 + 2j, 3 + 4j]
        assert info.actual_samples == 2
        request = getattr(interpreter._client, rpc).call_args.args[0]
        assert request.record_number == 3
        # number_of_samples counts complex samples, not floats.
        assert request.number_of_samples == 2
        assert request.timeout == 10.0

    @pytest.mark.parametrize('rpc, method, complex_dtype', [
        ('FetchIQMultiRecordComplexF64InterleavedIQ', 'fetch_iq_multi_record_complex_f64', numpy.complex128),
        ('FetchIQMultiRecordComplexF32InterleavedIQ', 'fetch_iq_multi_record_complex_f32', numpy.complex64),
    ])
    def test_fetch_multi_record(self, interpreter, rpc, method, complex_dtype):
        response_type = getattr(grpc_types, rpc + 'Response')
        getattr(interpreter._client, rpc).return_value = response_type(
            status=0,
            data=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            wfm_info=[_wfm_info(2), _wfm_info(2)])
        iq_data_arrays = numpy.zeros((2, 2), dtype=complex_dtype)

        infos = getattr(interpreter, method)('0', 0, 2, iq_data_arrays, 10.0)

        assert iq_data_arrays.tolist() == [[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]]
        assert len(infos) == 2
        request = getattr(interpreter._client, rpc).call_args.args[0]
        assert request.number_of_records == 2
        assert request.number_of_samples == 2

    def test_read_single_record(self, interpreter):
        rpc = 'ReadIQSingleRecordComplexF64InterleavedIQ'
        getattr(interpreter._client, rpc).return_value = grpc_types.ReadIQSingleRecordComplexF64InterleavedIQResponse(
            status=0, data=[1.5, -2.5, 3.5, -4.5, 5.5, -6.5], wfm_info=_wfm_info(3))
        iq_data_array = numpy.zeros(3, dtype=numpy.complex128)

        interpreter.read_iq_single_record_complex_f64('0', iq_data_array, 10.0)

        assert iq_data_array.tolist() == [1.5 - 2.5j, 3.5 - 4.5j, 5.5 - 6.5j]
        request = getattr(interpreter._client, rpc).call_args.args[0]
        assert request.data_array_size == 3

    def test_legacy_rpcs_are_not_used_for_f32_and_f64(self, interpreter):
        interpreter._client.FetchIQSingleRecordComplexF64InterleavedIQ.return_value = (
            grpc_types.FetchIQSingleRecordComplexF64InterleavedIQResponse(status=0, data=[0.0, 0.0], wfm_info=_wfm_info(1)))

        interpreter.fetch_iq_single_record_complex_f64('0', 0, numpy.zeros(1, dtype=numpy.complex128), 10.0)

        interpreter._client.FetchIQSingleRecordComplexF64.assert_not_called()

    def test_fetch_i16_stays_on_legacy_rpc(self, interpreter):
        interpreter._client.FetchIQSingleRecordComplexI16.return_value = grpc_types.FetchIQSingleRecordComplexI16Response(
            status=0,
            data=[grpc_complex_types.NIComplexI16(real=1, imaginary=2), grpc_complex_types.NIComplexI16(real=3, imaginary=4)],
            wfm_info=_wfm_info(2))
        iq_data_array = numpy.zeros(4, dtype=numpy.int16)

        interpreter.fetch_iq_single_record_complex_i16('0', 0, iq_data_array, 10.0)

        assert iq_data_array.tolist() == [1, 2, 3, 4]
        request = interpreter._client.FetchIQSingleRecordComplexI16.call_args.args[0]
        assert request.number_of_samples == 2


class TestDeembeddingStaysOnLegacyRpcs:
    def test_get_deembedding_sparameters(self, interpreter):
        interpreter._client.GetDeembeddingSparameters.return_value = grpc_types.GetDeembeddingSparametersResponse(
            status=0,
            number_of_ports=1,
            sparameters=[grpc_complex_types.NIComplexNumber(real=1.0, imaginary=2.0)])

        sparameters = interpreter.get_deembedding_sparameters()

        assert sparameters.tolist() == [[1 + 2j]]

    def test_create_deembedding_sparameter_table_array(self, interpreter):
        interpreter._client.CreateDeembeddingSparameterTableArray.return_value = (
            grpc_types.CreateDeembeddingSparameterTableArrayResponse(status=0))
        sparameters = numpy.array([1 + 1j, 2 + 2j, 3 + 3j, 4 + 4j], dtype=numpy.complex128)

        interpreter.create_deembedding_sparameter_table_array(
            'port', 'table', numpy.array([1.0e9]), sparameters, 2, interpreter_module.enums.SparameterOrientation.PORT1_TOWARDS_DUT)

        request = interpreter._client.CreateDeembeddingSparameterTableArray.call_args.args[0]
        assert [(c.real, c.imaginary) for c in request.sparameter_table] == [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0)]
