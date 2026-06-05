```bash
docker build -t rust_py11 -f docker/dockerfile .
docker run --name consolidation --rm -it -v $PWD:/py -w /py rust_py11 bash

# build rust lib
cd consolidation 
rm -rf .venv target && uv venv --python 3.11
source .venv/bin/activate
maturin build --release
uv pip install consolidation/target/wheels/consolidation-0.1.0-cp311-cp311-manylinux_2_35_x86_64.whl --system

# rust (fastest)
python3 consolidation_rust.py

# python (fast)
python3 consolidation_python.py

# pandas (slow)
python3 consolidation_pandas.py
```
