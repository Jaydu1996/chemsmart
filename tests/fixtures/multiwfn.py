"""Fixtures for Multiwfn job, runner, CLI, and parser tests."""

import pytest

from chemsmart.jobs.multiwfn.runner import FakeMultiwfnJobRunner
from chemsmart.jobs.multiwfn.settings import MultiwfnJobSettings
from chemsmart.settings.server import Server
from tests.helpers import write_text_file

# Minimal but structurally valid fchk: 2 atoms (C, H) with coordinates.
MINIMAL_FCHK = """\
Fake fchk file for Multiwfn tests
SP        R B3LYP/6-31G(d)
Number of atoms                            I               2
Atomic numbers                             I   N=           2
           6           1
Current cartesian coordinates              R   N=           6
  0.00000000E+00  0.00000000E+00  0.00000000E+00  2.00000000E+00  0.00000000E+00
  0.00000000E+00
"""

MULTIWFN_SERVER_YAML = """\
SERVER:
    SCHEDULER: PBS
    QUEUE_NAME: normal
    NUM_HOURS: 24
    MEM_GB: 375
    NUM_CORES: 64
    NUM_GPUS: 0
    NUM_THREADS: 64
    SUBMIT_COMMAND: qsub
    SCRATCH_DIR: null
    USE_HOSTS: false
MULTIWFN:
    EXEFOLDER: null
    LOCAL_RUN: True
    SCRATCH: False
    CONDA_ENV: null
    MODULES: null
    SCRIPTS: null
    ENVARS: null
"""

# Sample output matching the real Multiwfn CDFT layout (option 22 -> 2).
SAMPLE_CDFT_OUTPUT = """\
 Note: the E(HOMO) of TCE used for evaluating nucleophilicity index is the value evaluated at B3LYP/6-31G* level

 Hirshfeld charges, condensed Fukui functions and condensed dual descriptors
 Units used below are "e" (elementary charge)
     Atom     q(N)    q(N+1)   q(N-1)     f-       f+       f0      CDD
     1(C )   0.0215   0.0160   0.0552   0.0338   0.0054   0.0196  -0.0283
     2(O )  -0.1342  -0.1484  -0.0264   0.1079   0.0142   0.0610  -0.0937
     3(C )   0.0959   0.0713   0.1875   0.0916   0.0246   0.0581  -0.0670

 Condensed local electrophilicity/nucleophilicity index (e*eV)
     Atom              Electrophilicity          Nucleophilicity
     1(C )                  0.02040                  0.04751
     2(O )                  0.05322                  0.15180
     3(C )                  0.09234                  0.12888

 Condensed local softness (e/Hartree), relative electrophilicity/nucleophilicity (dimensionless) and condensed local hyper-softness (e/Hartree^2)
     Atom         s-          s+          s0        s+/s-       s-/s+       s(2)
     1(C )      0.2899      0.0467      0.1683      0.1611      6.2089     -2.0876
     2(O )      0.9261      0.1218      0.5240      0.1315      7.6060     -6.9056
     3(C )      0.7863      0.2113      0.4988      0.2687      3.7218     -4.9367

 E(N):     -977.927638 Hartree
 E(N+1):     -978.048630 Hartree
 E(N-1):     -977.690165 Hartree
 First vertical IP:     0.237473 Hartree,    6.4620 eV
 First vertical EA:     0.120992 Hartree,    3.2924 eV
 Hardness (=fundamental gap):    0.116481 Hartree,    3.1696 eV
 Softness:      8.585062 Hartree^-1,    0.3155 eV^-1
 Electrophilicity index:    0.137894 Hartree,    3.7523 eV
 Nucleophilicity index:     0.051711 Hartree,    1.4071 eV
"""

# Sample output matching the real Multiwfn ALIE surface analysis layout.
SAMPLE_ALIE_OUTPUT = """\
 Global surface minimum:  0.389384 a.u. at   3.911675  -2.160694   1.385478 Ang
 Global surface maximum:  0.639063 a.u. at   1.155033   3.444597  -0.931090 Ang

 The number of surface minima:    3
   #       a.u.         eV      kcal/mol           X/Y/Z coordinate(Angstrom)
     1  0.49943501   13.590318  313.400460      -6.348513  -2.368606   2.652485
     2  0.50860793   13.839925  319.156560      -6.061452   3.547374  -0.638364
     3  0.39719555   10.808241  249.244182      -5.792154  -1.419872  -0.166983

 The number of surface maxima:    1
   #       a.u.         eV      kcal/mol           X/Y/Z coordinate(Angstrom)
     1  0.63906300   17.389780  391.432977       7.558988  -3.062351  -0.786119
"""

# Sample output matching the real Multiwfn pi population layout.
SAMPLE_PIPOP_OUTPUT = """\
 Expected pi orbitals, occupation numbers and orbital energies (eV):
 Total number of pi orbitals:    11
 Total number of electrons in pi orbitals:   22.000000

 Population of atoms:
 Atom     1(C )    Population: -0.00399938    Net charge:  6.00399938
 Atom     2(O )    Population: -0.01509750    Net charge:  8.01509750
 Atom     3(C )    Population:  0.81261451    Net charge:  5.18738549
 Total net charge:  143.00000000

               ---------- Mulliken population analysis ----------
"""


@pytest.fixture()
def multiwfn_fchk_file(tmp_path):
    """A minimal .fchk file for Multiwfn tests."""
    return str(write_text_file(tmp_path / "mol.fchk", MINIMAL_FCHK))


@pytest.fixture()
def multiwfn_cdft_files(tmp_path):
    """Three minimal charge-state wavefunction files for CDFT tests."""
    files = []
    for stem in ("mol_N", "mol_Np1", "mol_Nm1"):
        files.append(
            str(write_text_file(tmp_path / f"{stem}.fchk", MINIMAL_FCHK))
        )
    return files


@pytest.fixture()
def multiwfn_settings_cdft():
    return MultiwfnJobSettings(jobtype="cdft")


@pytest.fixture()
def multiwfn_server(tmp_path):
    """Server built from a YAML containing a MULTIWFN section."""
    yaml_file = write_text_file(tmp_path / "server.yaml", MULTIWFN_SERVER_YAML)
    return Server.from_yaml(str(yaml_file))


@pytest.fixture()
def multiwfn_jobrunner_no_scratch(multiwfn_server):
    return FakeMultiwfnJobRunner(
        server=multiwfn_server, scratch=False, fake=True
    )


@pytest.fixture()
def sample_cdft_output_file(tmp_path):
    return str(write_text_file(tmp_path / "CDFT.txt", SAMPLE_CDFT_OUTPUT))


@pytest.fixture()
def sample_alie_output_file(tmp_path):
    return str(write_text_file(tmp_path / "alie.out", SAMPLE_ALIE_OUTPUT))


@pytest.fixture()
def sample_pipop_output_file(tmp_path):
    return str(write_text_file(tmp_path / "pipop.out", SAMPLE_PIPOP_OUTPUT))


@pytest.fixture()
def cdft_batch_directory(tmp_path):
    """Batch directory with two complete charge-state triples and one
    incomplete molecule, using the default pairing patterns."""
    batch_dir = tmp_path / "collection"
    for mol_id in ("1", "2"):
        write_text_file(batch_dir / f"PC-{mol_id}.fchk", MINIMAL_FCHK)
        write_text_file(batch_dir / f"rp_4_{mol_id}.fchk", MINIMAL_FCHK)
        write_text_file(batch_dir / f"op_4_{mol_id}.fchk", MINIMAL_FCHK)
    # incomplete molecule: N state only
    write_text_file(batch_dir / "PC-3.fchk", MINIMAL_FCHK)
    return str(batch_dir)


@pytest.fixture()
def wavefunction_batch_directory(tmp_path):
    """Batch directory of single-state wavefunction files."""
    batch_dir = tmp_path / "wavefunctions"
    for name in ("mol1", "mol2", "mol3"):
        write_text_file(batch_dir / f"{name}.fchk", MINIMAL_FCHK)
    return str(batch_dir)
