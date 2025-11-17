from setuptools import setup, find_packages
import sys

try:
    from setuptools import setup, find_packages
except ImportError:
    print("Please install or upgrade setuptools or pip to continue")
    sys.exit(1)

setup(
    name='commonocean_sim',
    version='1.0',
    description='Python tool for traffic simulation environment to CommonOcean scenarios.',
    keywords='autonomous automated vessels motion planning',
    author=' Hanna Krasowski, Stefan Schaerdinger',
    author_email='krasowski@berkeley.edu',
    license="BSD",
    packages=find_packages(exclude=['src', 'doc', 'tutorials', 'documentation','scenarios']),
    install_requires=[
        'commonocean-io==2025.1',
        'commonocean-drivability-checker==2025.1',
        'cvxpy~=1.5.3',
        'pyglet~=1.5.21',
        'pandas~=2.2.2'
    ],
)