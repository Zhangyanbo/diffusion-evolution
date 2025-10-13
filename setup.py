import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="diffevo",
    version="1.1.0",
    author="Yanbo Zhang",
    author_email="zhangybspm@gmail.com",
    description="Diffusion Evolutionary Algorithm",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Zhangyanbo/diffusion-evolution",
    project_urls={
        "Bug Tracker": "https://github.com/Zhangyanbo/diffusion-evolution/issues",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
    python_requires=">=3.6",
    install_requires=[
        'cma',
        'gymnasium',
        'pygame',
        'tqdm',
        'matplotlib',
        'numpy==1.26.4',
        'torch',
        'torchvision',
        'torchaudio',
        'pandas',
        'foobench @ git+https://github.com/bhartl/foobench.git',
        'pydantic',
        'pyyaml',
    ],
    entry_points={
        "console_scripts": [
            "diffevo-evaluate = run_evaluation:main",
        ],
    },
)
