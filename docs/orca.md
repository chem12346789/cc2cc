# ORCA

ORCA 6.1.1 and its compatible Open MPI 4.1.8 runtime are installed locally
under `$HOME/.local`:

- ORCA: `$HOME/.local/opt/orca-6.1.1`
- Open MPI: `$HOME/.local/opt/openmpi-4.1.8`
- Launcher: `$HOME/.local/bin/orca`

The launcher sets the ORCA and MPI executable/library paths before starting
ORCA. Run it with an input file:

```bash
$HOME/.local/bin/orca calculation.inp
```

To run `orca` by name in the current shell, add the launcher directory to
`PATH`:

```bash
export PATH="$HOME/.local/bin:$PATH"
orca calculation.inp
```

ORCA's parallel calculations use the bundled Open MPI runtime through this
launcher; for example, set the process count in the input file:

```text
%pal nprocs 2 end
```

Verification completed with serial and two-process H₂ HF calculations and a
two-process water CCSD(T) calculation. Each terminated normally; the serial
and parallel H₂ HF energies agreed.
