"""Slurm project setup and login handoff commands. Network execution is explicit."""
from pathlib import Path
import os, shlex, subprocess, sys

INTERACTIVE_BUNDLE_ENV = "THETA_SLURM_INTERACTIVE_BUNDLE"
from src.app.api.sites import BUNDLE_REQUIREMENTS, rsync_shell, safe_path, ssh_arguments
from src.app.api.workspace import WorkspacePaths

# Launches share one remote project root. Each launch stages its own upload, and
# activation plus submission run under this lock, so a second launch can never
# replace the bundle a first launch is about to submit.
LAUNCH_LOCK = '.thetaide/site-launch.lock'
LAUNCH_SCRIPTS = '.thetaide/site-launch'


def launch_script(experiment):
    """Remote script (relative to the project root) that submits an experiment's latest staged upload."""
    import hashlib
    return f'{LAUNCH_SCRIPTS}/{hashlib.sha256(experiment.encode()).hexdigest()[:16]}.sh'


def submission_command(config, experiment, site):
    """Stable before the upload finishes, so the desktop can copy it; the shell is at the project root."""
    return shlex.join(['bash', launch_script(experiment)])


def _locked(compute_command):
    """Serialize activation and submission against other launches into the same root."""
    return ['flock', LAUNCH_LOCK, 'bash', '-c', compute_command]


def _write_launch_script(root, config, experiment, uploaded):
    script = launch_script(experiment)
    label = ' '.join(experiment.split())
    body = ('#!/bin/bash\n'
            f'# Theta launch of {label}: staged bundle {uploaded["bundle_sha256"]}.\n'
            f'cd {shlex.quote(config["remote_root"])} || exit 1\n'
            f'exec {shlex.join(_locked(uploaded["compute_command"]))}\n')
    write = (f'cd {shlex.quote(config["remote_root"])} && mkdir -p {LAUNCH_SCRIPTS} && '
             f'cat > {script}.tmp && mv {script}.tmp {script}')
    subprocess.run([*ssh_arguments(root, config), config['host'], write], input=body, text=True, check=True)


def _command_vector(value, field):
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f'{field} must be a nonempty list of command arguments')
    return list(value)


def _interactive_arguments(config, resources, extra_flags, uploaded):
    """Return a shell-quoted argument string for a local Slurm allocation helper."""
    options = {'nodes': 'nodes', 'ntasks': 'ntasks', 'cores': 'cpus-per-task',
               'memory': 'mem', 'time': 'time', 'partition': 'partition',
               'account': 'account', 'qos': 'qos', 'gres': 'gres'}
    args = [f'--{flag}={resources[key]}' for key, flag in options.items() if resources.get(key)]
    root = config['remote_root']
    args += [f'--chdir={root}', *extra_flags]
    args += ['srun', '--nodes=1', '--ntasks=1', f'--cpus-per-task={resources["cores"]}', f'--chdir={root}',
             'env', f'{INTERACTIVE_BUNDLE_ENV}={uploaded["bundle_sha256"]}',
             *_locked(uploaded['compute_command'])]
    return shlex.join(args)


def _launch_interactive(root, site, experiment, config, settings, push):
    from src.app.api.config import compose_experiment
    from .execution import validate_allocation

    if not isinstance(settings, dict):
        raise ValueError('interactive_allocation must be a mapping')
    launcher = _command_vector(settings.get('command'), 'interactive_allocation.command')
    launcher[0] = os.path.expanduser(launcher[0])
    prepare = settings.get('prepare')
    if prepare is not None:
        prepare = _command_vector(prepare, 'interactive_allocation.prepare')
        prepare[0] = os.path.expanduser(prepare[0])
    paths = WorkspacePaths(root)
    cfg = compose_experiment(experiment, workspace=paths).cfg
    resources = validate_allocation(cfg, paths=paths)
    if not cfg.site.get('execution'):
        raise ValueError('Interactive allocation requires a scratch execution policy')
    if prepare:
        subprocess.run(prepare, cwd=root, check=True)
    uploaded = push(root, site, experiment, live_output=True, defer_activation=True)
    arguments = _interactive_arguments(config, resources, cfg.site.get('extra_sbatch_flags') or (), uploaded)
    print('Project upload complete. Requesting an interactive allocation and starting the compute step:', flush=True)
    print(arguments, flush=True)
    os.execvp(launcher[0], [*launcher, arguments])
    return 0


def launch_in_terminal(root, site, experiment):
    """Called inside the local terminal PTY. Upload, then replace this process with SSH."""
    import os
    from src.app.api.sites import connection, load_site, push
    root = Path(root).resolve()
    config = connection(root, site)
    print(f'Theta: preparing {experiment} for {site}', flush=True)
    profile = load_site(root, site)
    interactive = profile.get('interactive_allocation')
    if interactive is not None:
        return _launch_interactive(root, site, experiment, config, interactive, push)
    shell = _command_vector(profile.get('submission_shell', ['bash', '-l']), 'submission_shell')
    auto_submit = profile.get('auto_submit', False)
    if not isinstance(auto_submit, bool):
        raise ValueError('auto_submit must be true or false')
    # Stage without activating: activation happens at submission, under the launch lock.
    uploaded = push(root, site, experiment, live_output=True, defer_activation=True)
    _write_launch_script(root, config, experiment, uploaded)
    run = submission_command(config, experiment, site)
    # Without a local terminal (an agent or script), a remote pseudo-terminal has nothing to drive it:
    # srun --pty ends its step as soon as it reads end of input, before sbatch runs.
    attached = sys.stdin.isatty()
    if not attached and not auto_submit:
        raise ValueError('A launch without a terminal requires auto_submit: true')
    # An sbatch submission shell runs the launch script as its own short batch job, so
    # no login-node process owns an allocation. A cluster that kills long login-node
    # processes would otherwise leave the allocation held until its time limit.
    batch = any(Path(argument).name == 'sbatch' for argument in shell)
    if batch and not auto_submit:
        raise ValueError('An sbatch submission_shell requires auto_submit: true')
    if not attached or batch:
        shell = [argument for argument in shell if argument != '--pty']
    if batch:
        # The job appends to the submission log the client follows.
        script = shlex.quote(launch_script(experiment))
        print('\nProject upload staged. Submitting it as a batch job:', flush=True)
        print(shlex.join(shell) + ' ' + script, flush=True)
        shell_text = shlex.join(shell) + ' --open-mode=append --output="$log" ' + script
    elif auto_submit:
        # The submission shell runs the launch script as its command and ends with it.
        shell = [*shell, *shlex.split(run)]
        print('\nProject upload staged. Submitting it through the cluster submission shell:', flush=True)
        print(shlex.join(shell), flush=True)
    else:
        print('\nProject upload staged. Opening the cluster submission shell.', flush=True)
        print('At the shell prompt, paste the copied command and press Enter. It activates this upload '
              'and submits it; other launches wait for the lock instead of replacing the bundle.', flush=True)
        print('Run command (also copied by the desktop):\n' + run, flush=True)
    if not batch:
        shell_text = shlex.join(shell)
    if attached and not batch:
        remote = 'exec ' + shell_text
    else:
        # Detach the submission shell from this connection. If the client goes away,
        # only the log follower dies; the shell still finishes under its timeout
        # wrapper instead of dying on a closed pipe while it holds an allocation.
        remote = (f'mkdir -p {LAUNCH_SCRIPTS} && log=$(mktemp {LAUNCH_SCRIPTS}/submit-XXXXXX.log) && '
                  f'{{ setsid {shell_text} >> "$log" 2>&1 < /dev/null & }} && pid=$! && '
                  'echo "Submission log: $log" && tail -n +1 --pid="$pid" -f "$log"; wait "$pid"')
    # Composition prints nothing for minutes; keepalives stop an idle-timeout from dropping the follower.
    keepalive = [] if attached and not batch else ['-oServerAliveInterval=15', '-oServerAliveCountMax=8']
    command = [*ssh_arguments(root, config, attached), *keepalive, '--', config['host'],
               'cd ' + shlex.quote(config['remote_root']) + ' && ' + remote]
    os.execvp(command[0], command)
    return 0


def bootstrap_command(root, site, experiment):
    """First-run setup for one experiment: environment, bundle upload, then the bundle's requirements."""
    from src.app.api.sites import connection, load_site
    root = Path(root).resolve()
    if load_site(root, site).get('scheduler') == 'local':
        return shlex.join([sys.executable, '-m', 'pip', 'install', '-e', '.'])
    config = connection(root, site)
    profile = load_site(root, site)
    runtime_python = profile.get('python_executable')
    if runtime_python in (None, 'auto'):
        runtime_python = str(Path(config['remote_root']) / profile.get('venv_dir', 'venv') / 'bin/python3')
    elif not Path(runtime_python).is_absolute():
        runtime_python = str(Path(config['remote_root']) / runtime_python)
    environment_dir = str(Path(runtime_python).parent.parent)
    if Path(runtime_python).parent.name != 'bin':
        raise ValueError('Generate setup for a venv bin/python interpreter, or provision the custom interpreter manually')
    setup = ('mkdir -p ' + shlex.quote(config['remote_root']) + ' && cd ' + shlex.quote(config['remote_root']) +
             ' && python3 -m venv ' + shlex.quote(environment_dir))
    # The pushed bundle lists the requirements of the providers this experiment selects.
    install = ('cd ' + shlex.quote(config['remote_root']) + ' && ' +
               shlex.join([config['python'], '-m', 'pip', 'install', '-r', BUNDLE_REQUIREMENTS]))
    # Only emit text: the user chooses when to execute SSH, upload and package installation.
    return '\n'.join(['set -e', shlex.join([*ssh_arguments(root, config, True), '--', config['host'], setup]),
        shlex.join([sys.executable, str(WorkspacePaths(root).application / 'run_pipeline.py'), 'site', 'push', site, experiment, '--root', str(root)]),
        shlex.join([*ssh_arguments(root, config, True), '--', config['host'], install])])


def shortcuts(root, site):
    from src.app.api.sites import connection
    config = connection(root, site)
    directory = safe_path(root, config.get('_shortcuts', {}).get('directory', 'src/usr/sites/' + site.split('/')[0] + '/bin'))
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    import hashlib
    tag = hashlib.sha256(site.encode()).hexdigest()[:12]
    # The launcher belongs to the application, which need not be the workspace.
    launcher = str(WorkspacePaths(root).application / 'run_pipeline.py')
    commands = {
        'ssh': shlex.join([sys.executable, launcher, 'site', 'ssh', site, '--root', str(root)]),
        'push': shlex.join([sys.executable, launcher, 'site', 'push', '--root', str(root), site]) + ' "$@"',
        'sync': shlex.join([sys.executable, launcher, 'site', 'sync', site, '--root', str(root)]),
    }
    for action, command in commands.items():
        path = directory / f'theta-{action}-{tag}'
        path.write_text('#!/bin/sh\ncd ' + shlex.quote(str(root)) + ' || exit 1\nexec ' + command + '\n')
        path.chmod(0o700)
        paths.append(str(path))
    return paths


def verify_environment(bundle):
    """The running interpreter satisfies the requirements of the bundle's application and providers."""
    from importlib.metadata import version, PackageNotFoundError
    from packaging.requirements import Requirement
    for value in [*bundle['requirements']['application'], *bundle['requirements']['providers']]:
        requirement = Requirement(value)
        if requirement.marker and not requirement.marker.evaluate(): continue
        try: installed = version(requirement.name)
        except PackageNotFoundError as exc:
            raise ValueError(f'Missing dependency {value}; install the bundle requirements: '
                             f'python -m pip install -r {BUNDLE_REQUIREMENTS}') from exc
        if requirement.specifier and installed not in requirement.specifier:
            raise ValueError(f'Dependency {value} conflicts with installed {installed}')
