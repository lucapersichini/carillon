//! SETTING UP A PC FOR A RING (`mesh_peer::supervisor::setup`; roadmap R8). A few lines per PC, nothing changed on it without being shown first.
//!
//! On the first PC of a ring:  `qwen-ring-setup new-ring [--files FOLDER] [--ask-here] [--no-builder-key]`  makes the ring's secret, a builder's key (its secret half stays on this PC, its public half goes to the others), this PC's configuration and a join file;
//! on every other PC:          `qwen-ring-setup join FILE [--files FOLDER]`  takes the secret of the join file (carried by a USB stick or another way you trust: it holds the ring's secret) and makes the configuration;
//!                            `join FILE --guest` on a PC that only asks the ring (the coding agent's): people ask from it (`--ask-here`), it holds no node files and takes no place in a ring until it is told to join
//!                            (`{"supervisor": "join"}` at its door, which the agent's ring screen sends; the configuration keeps the choice);
//! on the PC that built the node files:  `qwen-ring-setup sign [--files FOLDER]`  reads the 16 files and signs the list of them (`node-files.manifest` beside them) with the builder's key; the other PCs take the list from one another
//!                            by copy, and hold, give and copy only files that are what it says;
//! on each, to see what is wrong:   `qwen-ring-setup check`  (changes nothing);
//! to start by itself:        `qwen-ring-setup install`  lists the steps (Task Scheduler for this user; the firewall's rules for the local network, which need an administrator) and **changes nothing**;
//!                            `qwen-ring-setup install --apply`  does them; `qwen-ring-setup uninstall [--apply]` takes them back;
//!                            `--user-steps` / `--admin-steps` do (or list) only the steps that need no administrator / only those that do: the coding agent's installer does the first as the user,
//!                            then the second from an elevated PowerShell (give `--home` there: an administrator's own folder is another one);
//!
//! Further: `--files FOLDER` (the node files; default: `node-files` beside the configuration), `--peer HOST[:PORT]` (another PC's supervisor, where broadcasts do not reach; repeatable), `--name NAME`,
//! `--no-builder-key` (`new-ring`: no builder's key, the seals alone keep the node files), `--ask-here` (this is the PC people ask the ring from: `--converse 127.0.0.1:7000`), `--out FILE` (where `new-ring` writes the join file), `--replace` (`join` takes the secret even where this PC holds another),
//! `--home FOLDER` (where this user's ring things are kept: `%LOCALAPPDATA%\mesh-moe`, `~/.local/share/mesh-moe`).
use mesh_peer::ring_access;
use mesh_peer::supervisor::manifest;
use mesh_peer::supervisor::setup::{
    self, ASK_HERE, Finding, Level, Outcome, Paths, SUPERVISOR_PORT, Settings, Step,
};
use std::path::PathBuf;

type Result<T> = std::result::Result<T, String>;

struct Options {
    command: String,
    file: Option<PathBuf>,
    files: Option<PathBuf>,
    peers: Vec<String>,
    name: Option<String>,
    converse: Option<String>,
    out: Option<PathBuf>,
    home: Option<PathBuf>,
    apply: bool,
    replace: bool,
    no_builder_key: bool,
    guest: bool,
    /// `install` and `uninstall`: only the steps that need an administrator (true), or only those that need none (false).
    admin_only: Option<bool>,
}

fn options() -> Result<Options> {
    let mut it = std::env::args().skip(1);
    let command = it.next().ok_or(
        "a command: new-ring, join FILE, sign, check, install, uninstall (qwen-ring-setup --help)",
    )?;
    let mut o = Options {
        command,
        file: None,
        files: None,
        peers: Vec::new(),
        name: None,
        converse: None,
        out: None,
        home: None,
        apply: false,
        replace: false,
        no_builder_key: false,
        guest: false,
        admin_only: None,
    };
    while let Some(flag) = it.next() {
        let mut value = |what: &str| it.next().ok_or(format!("{what} needs a value"));
        match flag.as_str() {
            "--apply" => o.apply = true,
            "--user-steps" | "--admin-steps" if o.admin_only.is_some() => {
                return Err("--user-steps and --admin-steps are not given together".into());
            }
            "--user-steps" => o.admin_only = Some(false),
            "--admin-steps" => o.admin_only = Some(true),
            "--replace" => o.replace = true,
            "--no-builder-key" => o.no_builder_key = true,
            "--ask-here" => o.converse = Some(ASK_HERE.to_string()),
            "--guest" => {
                o.guest = true;
                o.converse = Some(ASK_HERE.to_string());
            }
            "--files" => o.files = Some(PathBuf::from(value("--files")?)),
            "--peer" => o.peers.push(setup::peer_address(&value("--peer")?)?),
            "--name" => o.name = Some(value("--name")?),
            "--out" => o.out = Some(PathBuf::from(value("--out")?)),
            "--home" => o.home = Some(PathBuf::from(value("--home")?)),
            other if !other.starts_with("--") && o.command == "join" && o.file.is_none() => {
                o.file = Some(PathBuf::from(other))
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    Ok(o)
}

fn paths(o: &Options) -> Result<Paths> {
    let mut paths = Paths::of_this_user()?;
    if let Some(home) = &o.home {
        paths = Paths::under(home, paths.supervisor.parent().unwrap_or(home));
    }
    Ok(paths)
}

/// Writes the configuration, keeping the one that was there (as `ring.json.old`) when it differs.
fn write_config(paths: &Paths, settings: &Settings) -> Result<()> {
    let text = setup::config_text(paths, settings);
    if let Ok(old) = std::fs::read_to_string(&paths.config) {
        if old == text {
            println!("the configuration is as it was: {}", paths.config.display());
            return Ok(());
        }
        let beside = paths.config.with_extension("json.old");
        std::fs::write(&beside, old).map_err(|e| format!("{}: {e}", beside.display()))?;
        println!(
            "the configuration that was there is kept as {}",
            beside.display()
        );
    }
    ring_access::private_folder(&paths.home)
        .map_err(|e| format!("{}: {e}", paths.home.display()))?;
    std::fs::write(&paths.config, text).map_err(|e| format!("{}: {e}", paths.config.display()))?;
    println!("configuration written: {}", paths.config.display());
    Ok(())
}

fn settings(o: &Options, extra_peers: &[String], builder: Option<String>) -> Settings {
    let mut peers: Vec<String> = Vec::new();
    for p in extra_peers.iter().chain(&o.peers) {
        if !peers.contains(p) {
            peers.push(p.clone());
        }
    }
    Settings {
        files: o.files.clone(),
        peers,
        name: o.name.clone(),
        converse: o.converse.clone(),
        builder,
        guest: o.guest,
    }
}

fn new_ring(o: &Options) -> Result<()> {
    let paths = paths(o)?;
    let (fingerprint, created) =
        setup::make_secret(&paths).map_err(|e| format!("{}: {e}", paths.secret.display()))?;
    println!(
        "{} ring secret (fingerprint {fingerprint}): {}",
        if created {
            "new"
        } else {
            "the PC's own, kept,"
        },
        paths.secret.display()
    );
    let builder = if o.no_builder_key {
        None
    } else {
        let (public, made) = setup::make_builder_key(&paths)
            .map_err(|e| format!("{}: {e}", paths.builder_key.display()))?;
        println!(
            "{} builder's key (fingerprint {}): its secret half is {} and signs the list of the node files, so it stays on this PC alone; its public half goes to the others in the join file",
            if made { "new" } else { "the PC's own, kept," },
            manifest::fingerprint(&manifest::parse_key(&public)?),
            paths.builder_key.display()
        );
        Some(public)
    };
    write_config(&paths, &settings(o, &[], builder.clone()))?;
    let secret = std::fs::read_to_string(&paths.secret).map_err(|e| e.to_string())?;
    // the first PC's address is what the others look for where broadcasts do not reach
    let hint: Vec<String> = setup::lan_address()
        .map(|ip| format!("{ip}:{SUPERVISOR_PORT}"))
        .into_iter()
        .collect();
    let out = o.out.clone().unwrap_or_else(|| paths.join.clone());
    setup::write_join_file(&out, secret.trim(), &hint, builder.as_deref())
        .map_err(|e| format!("{}: {e}", out.display()))?;
    println!("join file written: {}", out.display());
    println!(
        "\nIt holds the ring's secret: anyone who has it can join the ring. Carry it to each other PC by a USB stick or another way you trust (not by e-mail or chat), run"
    );
    println!("    qwen-ring-setup join <the file>");
    println!(
        "there, and delete the file afterwards. Each PC shows the fingerprint {fingerprint}: it is the same on every PC of this ring."
    );
    if builder.is_some() {
        println!(
            "\nOnce the 16 node files are built, on this PC: qwen-ring-setup sign --files <their folder>. Until the list is signed no PC of this ring holds a node file (the others take the list from this PC)."
        );
    }
    println!("\nNext, on this PC: qwen-ring-setup check, then qwen-ring-setup install");
    Ok(())
}

fn join(o: &Options) -> Result<()> {
    let paths = paths(o)?;
    let file = o
        .file
        .clone()
        .ok_or("join FILE: the join file that new-ring wrote on the first PC")?;
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let (secret, peers, builder) = setup::read_join_file(&text)?;
    let taken = setup::take_secret(&paths, &secret, o.replace)?;
    println!(
        "ring secret {} (fingerprint {}): {}",
        if taken { "taken" } else { "already held" },
        setup::fingerprint(&secret),
        paths.secret.display()
    );
    if let Some(key) = &builder {
        println!(
            "builder's key (fingerprint {}): the node files are held to a list signed by it",
            manifest::fingerprint(&manifest::parse_key(key)?)
        );
    }
    write_config(&paths, &settings(o, &peers, builder))?;
    if o.guest {
        println!(
            "this PC only asks the ring: it holds no node files and takes no place in a ring until it is told to join (the agent's ring screen, or {{\"supervisor\": \"join\"}} at {ASK_HERE})"
        );
    }
    println!(
        "\nThe join file holds the secret: delete it now ({}).",
        file.display()
    );
    println!("Next, on this PC: qwen-ring-setup check, then qwen-ring-setup install");
    Ok(())
}

/// Signs the list of the node files in the folder given, or in the configuration's, or in the default one.
fn sign(o: &Options) -> Result<()> {
    let paths = paths(o)?;
    let folder = o
        .files
        .clone()
        .unwrap_or_else(|| setup::files_folder(&paths));
    let made = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let began = std::time::Instant::now();
    let list = setup::sign_files(&paths, &folder, made, |line| println!("{line}"))?;
    let public = manifest::public_of(&setup::read_builder_key(&paths)?)?;
    println!(
        "\nsigned in {:.0} s: the list of the 16 files (made at unix time {}, the builder's key {}) is kept as {}",
        began.elapsed().as_secs_f64(),
        list.made,
        manifest::fingerprint(&public),
        folder.join(manifest::NAME).display()
    );
    println!(
        "the other PCs take it from this one by copy (their supervisors ask for it); a list made later replaces it, and a file that is not what the list says is set aside as .damaged and copied again"
    );
    Ok(())
}

fn show(findings: &[Finding]) -> bool {
    for f in findings {
        let tag = match f.level {
            Level::Ok => "ok   ",
            Level::Warn => "warn ",
            Level::Problem => "NO   ",
        };
        println!("{tag}{}", f.text);
    }
    !findings.iter().any(|f| f.level == Level::Problem)
}

fn list(steps: &[Step]) {
    for (i, step) in steps.iter().enumerate() {
        println!(
            "{}. {}{}",
            i + 1,
            step.what,
            if step.admin { " [administrator]" } else { "" }
        );
        for (path, text) in &step.files {
            println!(
                "   writes {} ({} lines)",
                path.display(),
                text.lines().count()
            );
        }
        for command in &step.commands {
            for line in command.lines() {
                println!("   > {line}");
            }
        }
    }
}

fn steps(o: &Options, install: bool) -> Result<Vec<Step>> {
    let paths = paths(o)?;
    let all = if install {
        setup::install_steps(cfg!(windows), &paths)
    } else {
        setup::uninstall_steps(cfg!(windows), &paths)
    };
    Ok(all
        .into_iter()
        .filter(|step| o.admin_only.is_none_or(|admin| step.admin == admin))
        .collect())
}

fn run(o: &Options, install: bool) -> Result<bool> {
    let steps = steps(o, install)?;
    if !o.apply {
        println!(
            "Nothing was changed. These are the steps `{} --apply` takes:\n",
            if install { "install" } else { "uninstall" }
        );
        list(&steps);
        println!("\nThe files and commands above are what will be written and run, in this order.");
        return Ok(true);
    }
    let elevated = setup::elevated();
    if !elevated && steps.iter().any(|s| s.admin && !s.hint_only) {
        println!(
            "This is not an administrator's session: the steps marked [administrator] will be left (said below), the others done."
        );
    }
    let outcomes = setup::apply(&steps, elevated);
    let mut all = true;
    for (i, (step, outcome)) in steps.iter().zip(&outcomes).enumerate() {
        match outcome {
            Outcome::Done => println!(
                "{}. done: {}",
                i + 1,
                step.what.split(':').next().unwrap_or("")
            ),
            Outcome::Skipped(why) => {
                all &= step.hint_only;
                println!("{}. not done ({why}):\n   {}", i + 1, step.what);
            }
            Outcome::Failed(why) => {
                all = false;
                println!("{}. FAILED ({why}):\n   {}", i + 1, step.what);
            }
        }
    }
    Ok(all)
}

fn main() {
    if std::env::args()
        .nth(1)
        .is_some_and(|a| a == "--help" || a == "-h")
    {
        println!(
            "{}",
            include_str!("qwen-ring-setup.rs")
                .lines()
                .take_while(|l| l.starts_with("//!"))
                .map(|l| l.trim_start_matches("//!").trim_start())
                .collect::<Vec<_>>()
                .join("\n")
        );
        return;
    }
    let done = options().and_then(|o| match o.command.as_str() {
        "new-ring" => new_ring(&o).map(|()| true),
        "join" => join(&o).map(|()| true),
        "sign" => sign(&o).map(|()| true),
        "check" => paths(&o).map(|p| show(&setup::check(&p))),
        "install" => run(&o, true),
        "uninstall" => run(&o, false),
        other => Err(format!(
            "no command {other}: new-ring, join FILE, sign, check, install, uninstall"
        )),
    });
    match done {
        Ok(true) => {}
        Ok(false) => std::process::exit(2),
        Err(e) => {
            eprintln!("qwen-ring-setup: {e}");
            std::process::exit(1);
        }
    }
}
