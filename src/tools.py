"""Game tools for the level 2-3 agent: dice, character sheets, attack resolution.

Actions that change a character sheet (update_hp, use_spell_slot) are irreversible:
the agent loop asks the user for confirmation before running them (see agent.py).
The check is enforced in code, not left to the model.
"""
import copy
import json
import random
import re

from . import config

DICE_RE = re.compile(r"^\s*(\d*)d(\d+)\s*(?:([+-])\s*(\d+))?\s*$", re.I)


def ability_mod(score):
    return (score - 10) // 2


class GameState:
    """Character sheets plus a seeded dice roller. One instance per request,
    so every test case starts from the same sheets and the same dice."""

    def __init__(self, seed):
        with open(config.CHARACTERS, encoding="utf-8") as f:
            self.characters = json.load(f)
        self.rng = random.Random(seed)
        self.changes = []  # irreversible actions actually executed

    # -- helpers -------------------------------------------------------
    def _char(self, name):
        for key in self.characters:
            if key.lower() == str(name).strip().lower():
                return key, self.characters[key]
        raise ValueError(f"Unknown character '{name}'. Known: {', '.join(self.characters)}")

    def _roll(self, expr):
        m = DICE_RE.match(expr)
        if not m:
            raise ValueError(f"Bad dice expression '{expr}' (expected e.g. 2d6+3)")
        n = int(m.group(1) or 1)
        faces = int(m.group(2))
        if n > 100 or faces > 1000:
            raise ValueError("Too many dice")
        mod = int(m.group(4) or 0) * (-1 if m.group(3) == "-" else 1)
        rolls = [self.rng.randint(1, faces) for _ in range(n)]
        return rolls, mod, sum(rolls) + mod

    # -- tools ---------------------------------------------------------
    def roll_dice(self, expression, mode="normal"):
        mode = (mode or "normal").lower()
        if mode in ("advantage", "disadvantage"):
            r1, mod, t1 = self._roll(expression)
            r2, _, t2 = self._roll(expression)
            keep = max(t1, t2) if mode == "advantage" else min(t1, t2)
            return {"expression": expression, "mode": mode, "rolls": [r1, r2],
                    "totals": [t1, t2], "result": keep}
        rolls, mod, total = self._roll(expression)
        return {"expression": expression, "rolls": rolls, "modifier": mod, "result": total}

    def get_character(self, name):
        key, c = self._char(name)
        out = copy.deepcopy(c)
        out["name"] = key
        out["ability_modifiers"] = {a: ability_mod(s) for a, s in c["abilities"].items()}
        return out

    def resolve_attack(self, character, weapon, target_ac, mode="normal"):
        key, c = self._char(character)
        wname = next((w for w in c["weapons"] if w.lower() == str(weapon).strip().lower()), None)
        if wname is None:
            raise ValueError(f"{key} has no weapon '{weapon}'. Weapons: {', '.join(c['weapons'])}")
        w = c["weapons"][wname]
        ability = w["ability"]
        if "finesse" in w.get("properties", []):
            ability = "STR" if c["abilities"]["STR"] >= c["abilities"]["DEX"] else "DEX"
        mod = ability_mod(c["abilities"][ability])
        bonus = mod + (c["proficiency_bonus"] if w.get("proficient") else 0)
        d20 = self.roll_dice("1d20", mode)["result"]
        total = d20 + bonus
        crit = d20 == 20
        hit = crit or (d20 != 1 and total >= int(target_ac))
        dmg = None
        if hit:
            n, faces = w["damage"].split("d")
            dice = f"{int(n) * (2 if crit else 1)}d{faces}"
            rolls, _, s = self._roll(dice)
            dmg = {"dice": f"{dice}{mod:+d}", "rolls": rolls, "total": max(0, s + mod), "type": w["type"]}
        return {"attacker": key, "weapon": wname, "ability": ability, "attack_bonus": f"{bonus:+d}",
                "d20": d20, "attack_total": total, "target_ac": int(target_ac),
                "critical": crit, "hit": hit, "damage": dmg,
                "damage_formula": f"{w['damage']}{mod:+d}"}

    def update_hp(self, character, change):
        key, c = self._char(character)
        before = c["hp_current"]
        c["hp_current"] = max(0, min(c["hp_max"], before + int(change)))
        self.changes.append({"tool": "update_hp", "character": key, "change": int(change),
                             "hp_before": before, "hp_after": c["hp_current"]})
        return {"character": key, "hp_before": before, "hp_after": c["hp_current"], "hp_max": c["hp_max"]}

    def use_spell_slot(self, character, slot_level):
        key, c = self._char(character)
        slots = c.get("spell_slots", {})
        lvl = str(int(slot_level))
        if slots.get(lvl, 0) <= 0:
            raise ValueError(f"{key} has no level {lvl} spell slot left. Slots: {slots}")
        slots[lvl] -= 1
        self.changes.append({"tool": "use_spell_slot", "character": key, "slot_level": int(lvl),
                             "remaining": slots[lvl]})
        return {"character": key, "slot_level": int(lvl), "remaining": slots[lvl]}


IRREVERSIBLE = {"update_hp", "use_spell_slot"}

# Variant "searchfirst" (N2b / N3b), added after reading the N2 errors: the only change
# is this tool description, which tells the model when it must search.
SEARCH_FIRST_DESCRIPTION = (
    "Search the D&D 5e System Reference Document (SRD 5.1). Returns numbered passages to cite as [n]. "
    "Call this tool BEFORE answering any question about rules, conditions, spells, monsters (AC, hit points), "
    "items or class features, and also to look up a monster's statistics before an attack. "
    "Never answer a rules question from memory: if the search finds nothing relevant, say \"I don't know\".")

# JSON schemas sent to the model (Ollama / OpenAI tool format).
SCHEMAS = [
    {"type": "function", "function": {
        "name": "search_rules",
        "description": "Search the D&D 5e System Reference Document (SRD 5.1). Returns numbered passages to cite as [n].",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, in English"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "roll_dice",
        "description": "Roll dice such as '1d20', '2d6+3' or '8d6'. mode: normal, advantage or disadvantage.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string"},
            "mode": {"type": "string", "enum": ["normal", "advantage", "disadvantage"]}},
            "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "get_character",
        "description": "Read a player character's sheet (abilities, modifiers, HP, AC, weapons, spells). Characters: Brakka, Ilyra, Sable, Maren.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"}}, "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "resolve_attack",
        "description": "Make a weapon attack for a player character against a target AC: computes the attack bonus, rolls the d20 and, on a hit, the damage.",
        "parameters": {"type": "object", "properties": {
            "character": {"type": "string"},
            "weapon": {"type": "string"},
            "target_ac": {"type": "integer"},
            "mode": {"type": "string", "enum": ["normal", "advantage", "disadvantage"]}},
            "required": ["character", "weapon", "target_ac"]}}},
    {"type": "function", "function": {
        "name": "update_hp",
        "description": "Change a character's current hit points on their sheet (negative = damage, positive = healing). Irreversible: the user is asked to confirm.",
        "parameters": {"type": "object", "properties": {
            "character": {"type": "string"},
            "change": {"type": "integer"}}, "required": ["character", "change"]}}},
    {"type": "function", "function": {
        "name": "use_spell_slot",
        "description": "Spend one spell slot of the given level on a character's sheet. Irreversible: the user is asked to confirm.",
        "parameters": {"type": "object", "properties": {
            "character": {"type": "string"},
            "slot_level": {"type": "integer"}}, "required": ["character", "slot_level"]}}},
]
