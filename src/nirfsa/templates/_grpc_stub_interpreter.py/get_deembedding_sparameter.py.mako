<%page args="f, config, method_template"/>\
<%
    '''Retrieves S-parameters from the gRPC call response and converts them to a reshaped numpy array.'''
    import build.helper as helper
    use_interleaved = config.get('use_interleaved_iq_grpc', False)
    grpc_name = 'GetDeembeddingSparameters' + ('InterleavedIQ' if use_interleaved else '')
%>\

    def ${f['interpreter_name']}(self):
        import numpy as np
        response = self._invoke(
            self._client.${grpc_name},
            grpc_types.${grpc_name}Request(vi=self._vi),
        )
        number_of_ports = response.number_of_ports
% if use_interleaved:
        sparameters = np.array(response.sparameters, dtype=np.float64).view(np.complex128)
% else:
        sparameters = np.array([c.real + 1j * c.imaginary for c in response.sparameters], dtype=np.complex128)
% endif
        sparameters = sparameters.reshape((number_of_ports, number_of_ports))
        return sparameters
