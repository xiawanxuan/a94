try:
    from . import spectrum_pb2
    from . import spectrum_pb2_grpc
    PROTO_AVAILABLE = True
except ImportError:
    PROTO_AVAILABLE = False
    spectrum_pb2 = None
    spectrum_pb2_grpc = None
    import warnings
    warnings.warn(
        "gRPC protobuf files not compiled. Run scripts/compile_proto.bat or "
        "scripts/compile_proto.sh to generate them. gRPC functionality will be disabled."
    )
