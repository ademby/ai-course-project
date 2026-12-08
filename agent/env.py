"""Block 1 - Environment model, state, JSON interface -> symbolic facts."""
import json, copy
from dataclasses import dataclass, field
from typing import List, Dict

@dataclass
class Patient:
    pid: str
    age: int
    hr: float
    sbp: float            # systolic BP
    spo2: float
    temp: float
    rr: float = 18
    symptoms: List[str] = field(default_factory=list)
    history: List[dict] = field(default_factory=list)   # [{hr,sbp,spo2,rr,temp}, ...] oldest->newest
    status: str = "waiting"                             # waiting | under_treatment

@dataclass
class Doctor:
    did: str
    specialty: str
    available: bool = True

@dataclass
class Bed:
    bid: str
    btype: str            # ICU | ER | ROOM
    available: bool = True

@dataclass
class Equipment:
    eid: str
    etype: str            # Oxygen, Monitor ...
    available: bool = True

def bp_category(sbp): return "Low" if sbp < 100 else ("High" if sbp >= 160 else "Normal")

class Environment:
    """State = patients + doctors + beds + equipment (+ assignments). Mutable, supports dynamic updates."""
    def __init__(self):
        self.patients: Dict[str, Patient] = {}
        self.doctors: Dict[str, Doctor] = {}
        self.beds: Dict[str, Bed] = {}
        self.equipment: Dict[str, Equipment] = {}
        self.log: List[str] = []

    @classmethod
    def from_json(cls, d):
        e = cls()
        for p in d.get("patients", []): e.add_patient(Patient(**p), log=False)
        for x in d.get("doctors", []): e.doctors[x["did"]] = Doctor(**x)
        for x in d.get("beds", []): e.beds[x["bid"]] = Bed(**x)
        for x in d.get("equipment", []): e.equipment[x["eid"]] = Equipment(**x)
        return e
    @classmethod
    def load(cls, path): return cls.from_json(json.load(open(path)))

    def add_patient(self, p: Patient, log=True):
        if not p.history:
            p.history = [dict(hr=p.hr, sbp=p.sbp, spo2=p.spo2, rr=p.rr, temp=p.temp)]
        self.patients[p.pid] = p
        if log: self.log.append(f"EVENT new patient {p.pid}")
    def set_resource(self, rid, available: bool):
        for coll in (self.doctors, self.beds, self.equipment):
            if rid in coll:
                coll[rid].available = available
                self.log.append(f"EVENT resource {rid} available={available}")
                return
        raise KeyError(rid)
    def add_measurement(self, pid, hr, sbp, spo2, rr=None, temp=None):
        p = self.patients[pid]
        rr = p.rr if rr is None else rr; temp = p.temp if temp is None else temp
        p.history.append(dict(hr=hr, sbp=sbp, spo2=spo2, rr=rr, temp=temp))
        p.hr, p.sbp, p.spo2, p.rr, p.temp = hr, sbp, spo2, rr, temp
        self.log.append(f"EVENT new measurement for {pid}")
    def clone(self): return copy.deepcopy(self)

    def to_facts(self):
        F = []
        for p in self.patients.values():
            F += [("Patient", p.pid), ("Age", p.pid, p.age), ("HeartRate", p.pid, p.hr),
                  ("OxygenSaturation", p.pid, p.spo2), ("Temperature", p.pid, p.temp),
                  ("RespRate", p.pid, p.rr), ("BloodPressure", p.pid, bp_category(p.sbp))]
            if bp_category(p.sbp) == "Low": F.append(("LowBloodPressure", p.pid))
            if p.spo2 < 92: F.append(("LowOxygen", p.pid))
            if p.temp >= 38.0: F.append(("Fever", p.pid))
            for s in p.symptoms: F.append(("HasSymptom", p.pid, s))
            F.append(("PatientWaiting", p.pid) if p.status == "waiting" else ("UnderTreatment", p.pid))
        for d in self.doctors.values():
            F += [("Doctor", d.did), ("Specialty", d.did, d.specialty)]
            if d.available: F.append(("Available", d.did))
        for b in self.beds.values():
            F += [("Bed", b.bid), ("Type", b.bid, b.btype)]
            if b.available: F.append(("Available", b.bid))
        for q in self.equipment.values():
            F += [("Equipment", q.eid), ("Type", q.eid, q.etype)]
            if q.available: F.append(("Available", q.eid))
        return F

    def summary(self):
        av = lambda c: [k for k, v in c.items() if v.available]
        return (f"patients={list(self.patients)} doctors_free={av(self.doctors)} "
                f"beds_free={av(self.beds)} equipment_free={av(self.equipment)}")
