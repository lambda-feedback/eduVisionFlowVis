
from lf_toolkit import create_server, run

from .evaluation import evaluation_function
from .preview import preview_function
from .request_capture import capture_requests

def main():
    """Run the IPC server with the evaluation and preview functions.
    """
    server = create_server()

    server.eval(evaluation_function)
    server.preview(preview_function)
    # Lets `debug` and `preview_debug` show the whole request, not just what
    # lf_toolkit passes on.
    capture_requests(server)

    run(server)

if __name__ == "__main__":
    main()