"""Start the single-supervisor ASGI service on loopback."""
import argparse

import uvicorn


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8000)
    args=parser.parse_args()
    uvicorn.run("fitvision.service.api:create_app",factory=True,host=args.host,port=args.port,workers=1,
                limit_concurrency=128,access_log=False)


if __name__=="__main__":
    main()
