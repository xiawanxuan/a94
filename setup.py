from setuptools import setup, find_packages

setup(
    name='spectrum-monitor',
    version='1.0.0',
    description='Distributed Radio Spectrum Monitoring and Interference Localization System',
    author='Radio Regulatory Authority',
    packages=find_packages(),
    python_requires='>=3.9',
    install_requires=[
        'click>=8.1.0',
        'numpy>=1.24.0',
        'scipy>=1.10.0',
        'psycopg2-binary>=2.9.0',
        'redis>=4.5.0',
        'grpcio>=1.53.0',
        'grpcio-tools>=1.53.0',
        'protobuf>=4.22.0',
        'python-dotenv>=1.0.0',
        'rich>=13.3.0',
        'pandas>=2.0.0',
    ],
    extras_require={
        'dev': [
            'pytest>=7.0',
            'pytest-benchmark>=4.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'spectrum=spectrum_monitor.frontend.cli:cli',
        ],
    },
)
