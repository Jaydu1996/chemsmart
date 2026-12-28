###########################
 Multiwfn Wavefunction Jobs
###########################

CHEMSMART automates three Multiwfn analyses: conceptual density functional theory (CDFT) descriptors, average local
ionization energy (ALIE) surface minima, and atomic pi electron populations from pi-type localized molecular orbitals.
Multiwfn is an external program and must be installed separately from the `Multiwfn website <http://sobereva.com/multiwfn>`_.

*******************************
 Installation and Configuration
*******************************

Set ``MULTIWFN.EXEFOLDER`` to the directory containing the Multiwfn executable in the selected server YAML file:

.. code:: yaml

   MULTIWFN:
       EXEFOLDER: ~/bin/Multiwfn
       LOCAL_RUN: True
       SCRATCH: False
       CONDA_ENV: null
       MODULES: null
       SCRIPTS: null
       ENVARS: null

Alternatively, run ``chemsmart config multiwfn --folder /path/to/Multiwfn``. Set ``CHEMSMART_CONFIG_DIR`` to use a separate
configuration directory. On Linux, CHEMSMART also recognizes the official ``Multiwfn_noGUI`` binary. Set ``EXEFOLDER`` to
``null`` or omit it to resolve Multiwfn from ``PATH``. CHEMSMART supplies ``-silent`` and the requested thread count through ``-nt``, writes
a matching ``settings.ini``, and sets ``Multiwfnpath`` when an installation folder is configured.

Use ``-nt/--num-threads`` before the analysis subcommand to override the server's core count:

.. code:: bash

   chemsmart run multiwfn -f molecule.fchk -nt 8 alie

*********************
 Input and Execution
*********************

Accepted wavefunction extensions are ``.chk``, ``.fchk``, ``.fch``, ``.wfn``, ``.wfx``, ``.molden``, ``.gms``, and ``.mwfn``.
An analysis may require basis-function or orbital information that is absent from some formats; follow the corresponding
Multiwfn manual requirements. Wavefunction files supplied to one job must have distinct basenames after conversion because
they are staged in one run directory.

For Gaussian binary checkpoints, CHEMSMART uses ``formchk`` from ``PATH`` or the server's ``GAUSSIAN.EXEFOLDER`` to
write a ``.fchk`` in the job directory. ALIE uses the converted file for nearest-atom assignment. For directory mode, use
``-t chk`` to select binary checkpoints.

.. code:: bash

   chemsmart run multiwfn -f molecule.chk alie
   chemsmart run multiwfn -d ./checkpoints -t chk pipop
   chemsmart run multiwfn -f mol_N.chk -f mol_Np1.chk -f mol_Nm1.chk cdft

Local execution uses ``chemsmart run`` and cluster submission uses ``chemsmart sub``:

.. code:: bash

   chemsmart run multiwfn -f molecule.fchk -l molecule alie
   chemsmart sub -s cluster multiwfn -f molecule.fchk -l molecule pipop

Each job creates a folder containing its keystroke input, console ``.out`` and ``.err`` files, analysis outputs, and CSV
results. Rerunning a job preserves previous generated outputs in a timestamped ``bk.YYYY-MM-DD_HH-MM-SS`` folder.
``--skip-completed`` accepts only outputs containing complete parsed results; incomplete or truncated results are rerun.

*****
 CDFT
*****

The ``cdft`` command runs Multiwfn main function 22, option 2. Supply exactly three wavefunctions in **N, N+1, N-1**
electron order:

.. code:: bash

   chemsmart run multiwfn \
       -f mol_N.fchk -f mol_Np1.fchk -f mol_Nm1.fchk \
       -l mol cdft

The three states must represent the same geometry, atom ordering, electronic-structure method, and basis set. Charge and
multiplicity should describe the intended N, N+1, and N-1 states. The command does not infer or reorder charge states
from their filenames.

Multiwfn writes the descriptor results to ``CDFT.txt``; the ``.out`` file is the console log and is not the descriptor
source. CHEMSMART validates all three condensed tables and all global quantities before creating:

-  ``<label>_hirshfeld.csv`` — Hirshfeld charges for N, N+1, and N-1
-  ``<label>_fukui.csv`` — condensed Fukui functions
-  ``<label>_CDD.csv`` — condensed dual descriptor
-  ``<label>_softness.csv`` — local and relative softness and hyper-softness
-  ``<label>_philicity.csv`` — local electrophilicity and nucleophilicity
-  ``<label>_global_CDFT.csv`` — state energies, IP, EA, hardness, softness, and philicity indices

The nucleophilicity index follows Multiwfn's convention, including its fixed tetracyanoethylene HOMO reference evaluated
at B3LYP/6-31G*. It is not recomputed at the input wavefunction's level of theory.

CDFT Batch Pairing
==================

In directory mode, each filename regex must contain exactly one capture group for the molecule identifier. The default
patterns are ``PC-(\d+)`` for N, ``rp_4_(\d+)`` for N+1, and ``op_4_(\d+)`` for N-1. Override them for other naming
conventions:

.. code:: bash

   chemsmart run multiwfn -d ./charge_states -t fchk cdft \
       --n-pattern '(.+)_N\.fchk' \
       --np1-pattern '(.+)_Np1\.fchk' \
       --nm1-pattern '(.+)_Nm1\.fchk'

Complete triples become jobs in identifier order. Incomplete triples are reported and skipped. Ambiguous state matches,
duplicate identifiers, invalid regexes, and patterns without exactly one capture group are errors. ``--append-label``
adds a suffix to each generated label; ``--label`` is restricted to single-job mode.

*****
 ALIE
*****

The ``alie`` command maps average local ionization energy on the 0.001 a.u. electron-density surface and extracts its
minima:

.. code:: bash

   chemsmart run multiwfn -f molecule.fchk alie
   chemsmart run multiwfn -d ./wavefunctions -t fchk -a surface alie

``<label>_ALIE_minima.csv`` contains ALIE in atomic units, eV, and kcal/mol, minimum coordinates in Angstrom, and the
nearest atom and distance when coordinates can be read from an fchk/fch input. A valid result with zero minima produces
an empty table with the same columns. Lower ALIE values identify sites more susceptible to electrophilic attack.

In directory mode (``-d``), local execution with ``chemsmart run`` also writes a consolidated table ``ALIE_consolidated.csv``
in the current working directory after all jobs finish. Pass ``-o/--consolidated-output`` after ``alie`` to choose another
path (``--consolidated-output`` is only valid with ``-d``). Each row holds one surface minimum: ``molecule`` (job label),
``minimum_id``, ``ALIE_kcalmol``, ``nearest_atom``, ``nearest_element``, and ``dist_to_atom_Ang``, followed by the six global
CDFT descriptors ``IP_eV``, ``EA_eV``, ``hardness_eV``, ``softness_eV^-1``, ``electrophilicity_eV``, and ``nucleophilicity_eV``.
The global values are looked up per molecule label in ``<cdft-dir>/<label>/CDFT.txt``,
``<cdft-dir>/<label>/<label>_global_CDFT.csv``, or ``<cdft-dir>/<label>_global_CDFT.csv``; ``--cdft-dir`` defaults to the
current working directory. Molecules without CDFT results get blank global values. Jobs whose ALIE output is incomplete
are skipped when building this table.

***************
 Pi Population
***************

The ``pipop`` command localizes occupied orbitals with Pipek–Mezey localization, identifies pi-type LMOs without
assuming a molecular plane, sets all other orbital occupations to zero, and performs Mulliken population analysis:

.. code:: bash

   chemsmart run multiwfn -f molecule.fchk pipop
   chemsmart run multiwfn -d ./wavefunctions -t fchk pipop

``<label>_pi_population.csv`` contains each atom's pi electron population. The console log records the pi orbital and
electron counts. The input must contain the basis functions and molecular orbitals required for localization. Mulliken
populations are unreliable with diffuse basis functions; see the Multiwfn manual before interpreting such results.
