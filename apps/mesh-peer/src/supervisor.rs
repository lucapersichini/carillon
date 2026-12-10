//! THE SUPERVISOR: a program on every PC that finds the others, chooses the ring they can form, runs this PC's node of it, forms it again when a PC goes or comes, and copies the node files each PC should hold
//! (roadmap R3.2, R5). Nothing of the ring is set by hand: neither its size, nor who has which place, nor who holds which files.
//!
//! The supervisors speak once a second (`wire`), sealed with the ring's secret. The one with the smallest name among those heard decides (`decide`); the others do as the latest plan says. If two groups of PCs
//! cannot hear each other, each forms what it can.
//!
//! People ask the ring from any PC whose supervisor has a door (`--converse`): its own node 0's, or, when node 0 is on another PC, through that PC's supervisor (`talk`, sealed). A PC started with `--guest` only asks:
//! it holds no files, has no place in any ring and copies nothing, until it is told to join (`{"supervisor": "join"}` at its door).
pub mod copy;
pub mod decide;
pub mod door;
pub mod files;
pub mod manifest;
pub mod plan;
pub mod run;
pub mod seal;
pub mod setup;
pub mod talk;
pub mod wire;
