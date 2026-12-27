"""Ableton Live 12 の Live Set (.als) を生成する。Live の起動状態も扱う。

Live 同梱の「8-Track Template.als」を土台にして、オーディオトラックを
必要な数だけ複製し、アレンジメントビューにオーディオクリップを並べる。
.als は gzip 圧縮された XML。
"""

from __future__ import annotations

import copy
import gzip
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from time import sleep
from xml.sax.saxutils import quoteattr

LIVE = "Ableton Live 12 Suite"
LIVE_ID = "com.ableton.live"
TEMPLATE = Path(
    f"/Applications/{LIVE}.app/Contents/App-Resources"
    "/Core Library/Templates/8-Track Template.als"
)

# マスター用の Limiter はこのテンプレートに入っているものを借りる
LIMITER_SOURCE = TEMPLATE.with_name("Quick Start Song.als")
# マスター用の Saturator は、Core Library の既定のプリセットを借りる
SATURATOR_SOURCE = TEMPLATE.parents[1] / "Defaults/Audio Effects/Saturator.adv"
SATURATOR_DIGITAL_CLIP = 6  # Saturator の Type。0 dBFS を超えた分を切り落とす

# 文書全体で一意でなければならない Id を持つ要素。
# これ以外の Id はリスト内の添字なので複製してもそのままでよい。
POINTEE_TAGS = {
    "AutomationTarget",
    "ModulationTarget",
    "Pointee",
    "VolumeModulationTarget",
    "TranspositionModulationTarget",
    "TransientEnvelopeModulationTarget",
    "GrainSizeModulationTarget",
    "FluxModulationTarget",
    "SampleOffsetModulationTarget",
    "ComplexProFormantsModulationTarget",
    "ComplexProEnvelopeModulationTarget",
}

WARP_REPITCH = 3  # セットのテンポと素材のテンポが同じなら無加工で再生される


def _live_pid() -> str | None:
    pids = subprocess.run(["pgrep", "-x", "Live"], capture_output=True, text=True).stdout.split()
    return pids[0] if pids else None


def live_has_open(folder: Path) -> bool:
    """Live が folder の中のファイルを開いているか。開いているセットのサンプルは開いたままになる。"""
    pid = _live_pid()
    if pid is None:
        return False
    names = subprocess.run(["lsof", "-p", pid, "-Fn"], capture_output=True, text=True).stdout
    return any(line.startswith(f"n{folder}/") for line in names.splitlines())


def quit_live() -> bool:
    """Live に通常の終了を頼む。保存の確認が出ると Live は終了しないので、そのときは False。"""
    if _live_pid() is None:
        return True
    ask = subprocess.Popen(["osascript", "-e", f'tell application id "{LIVE_ID}" to quit'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(20):
        if _live_pid() is None:
            break
        sleep(1)
    ask.kill()  # 保存の確認が出ている間、osascript は返ってこない
    return _live_pid() is None


@dataclass
class Clip:
    name: str
    file: Path  # プロジェクトフォルダ内の WAV
    start: float  # 開始位置（拍）
    length: float  # 長さ（拍）。WAV の長さと一致させる
    frames: int
    sample_rate: int
    color: int = 0


@dataclass
class Track:
    name: str
    color: int
    volume: float = 1.0  # フェーダーの線形ゲイン（1.0 = 0 dB）
    clips: list[Clip] = field(default_factory=list)


def _clip_xml(clip_id: int, clip: Clip, tempo: float, project_dir: Path) -> ET.Element:
    end = clip.start + clip.length
    rel = clip.file.relative_to(project_dir).as_posix()
    marker_sec = 0.03125 * 60.0 / tempo
    name = quoteattr(clip.name)
    xml = f"""
<AudioClip Id="{clip_id}" Time="{clip.start!r}">
	<LomId Value="0" />
	<LomIdView Value="0" />
	<CurrentStart Value="{clip.start!r}" />
	<CurrentEnd Value="{end!r}" />
	<Loop>
		<LoopStart Value="0" />
		<LoopEnd Value="{clip.length!r}" />
		<StartRelative Value="0" />
		<LoopOn Value="false" />
		<OutMarker Value="{clip.length!r}" />
		<HiddenLoopStart Value="0" />
		<HiddenLoopEnd Value="{clip.length!r}" />
	</Loop>
	<Name Value={name} />
	<Annotation Value="" />
	<Color Value="{clip.color}" />
	<LaunchMode Value="0" />
	<LaunchQuantisation Value="0" />
	<TimeSignature>
		<TimeSignatures>
			<RemoteableTimeSignature Id="0">
				<Numerator Value="4" />
				<Denominator Value="4" />
				<Time Value="0" />
			</RemoteableTimeSignature>
		</TimeSignatures>
	</TimeSignature>
	<Envelopes>
		<Envelopes />
	</Envelopes>
	<ScrollerTimePreserver>
		<LeftTime Value="0" />
		<RightTime Value="{clip.length!r}" />
	</ScrollerTimePreserver>
	<TimeSelection>
		<AnchorTime Value="0" />
		<OtherTime Value="0" />
	</TimeSelection>
	<Legato Value="false" />
	<Ram Value="false" />
	<GrooveSettings>
		<GrooveId Value="-1" />
	</GrooveSettings>
	<Disabled Value="false" />
	<VelocityAmount Value="0" />
	<FollowAction>
		<FollowTime Value="4" />
		<IsLinked Value="true" />
		<LoopIterations Value="1" />
		<FollowActionA Value="4" />
		<FollowActionB Value="0" />
		<FollowChanceA Value="100" />
		<FollowChanceB Value="0" />
		<JumpIndexA Value="1" />
		<JumpIndexB Value="1" />
		<FollowActionEnabled Value="false" />
	</FollowAction>
	<Grid>
		<FixedNumerator Value="1" />
		<FixedDenominator Value="16" />
		<GridIntervalPixel Value="20" />
		<Ntoles Value="2" />
		<SnapToGrid Value="true" />
		<Fixed Value="false" />
	</Grid>
	<FreezeStart Value="0" />
	<FreezeEnd Value="0" />
	<IsWarped Value="true" />
	<TakeId Value="0" />
	<IsInKey Value="false" />
	<ScaleInformation>
		<Root Value="0" />
		<Name Value="0" />
	</ScaleInformation>
	<AutomationEnvelopesListWrapper LomId="0" />
	<SampleRef>
		<FileRef>
			<RelativePathType Value="3" />
			<RelativePath Value={quoteattr(rel)} />
			<Path Value={quoteattr(str(clip.file))} />
			<Type Value="2" />
			<LivePackName Value="" />
			<LivePackId Value="" />
			<OriginalFileSize Value="0" />
			<OriginalCrc Value="0" />
			<SourceHint Value="" />
		</FileRef>
		<LastModDate Value="{int(clip.file.stat().st_mtime)}" />
		<SourceContext />
		<SampleUsageHint Value="0" />
		<DefaultDuration Value="{clip.frames}" />
		<DefaultSampleRate Value="{clip.sample_rate}" />
		<SamplesToAutoWarp Value="0" />
	</SampleRef>
	<Onsets>
		<UserOnsets />
		<HasUserOnsets Value="false" />
	</Onsets>
	<WarpMode Value="{WARP_REPITCH}" />
	<GranularityTones Value="30" />
	<GranularityTexture Value="65" />
	<FluctuationTexture Value="25" />
	<TransientResolution Value="6" />
	<TransientLoopMode Value="2" />
	<TransientEnvelope Value="100" />
	<ComplexProFormants Value="100" />
	<ComplexProEnvelope Value="128" />
	<Sync Value="true" />
	<HiQ Value="true" />
	<Fade Value="true" />
	<Fades>
		<FadeInLength Value="0" />
		<FadeOutLength Value="0" />
		<ClipFadesAreInitialized Value="true" />
		<CrossfadeInState Value="0" />
		<FadeInCurveSkew Value="0" />
		<FadeInCurveSlope Value="0" />
		<FadeOutCurveSkew Value="0" />
		<FadeOutCurveSlope Value="0" />
		<IsDefaultFadeIn Value="false" />
		<IsDefaultFadeOut Value="false" />
	</Fades>
	<PitchCoarse Value="0" />
	<PitchFine Value="0" />
	<SampleVolume Value="1" />
	<WarpMarkers>
		<WarpMarker Id="0" SecTime="0" BeatTime="0" />
		<WarpMarker Id="1" SecTime="{marker_sec!r}" BeatTime="0.03125" />
	</WarpMarkers>
	<SavedWarpMarkersForStretched />
	<MarkersGenerated Value="true" />
	<IsSongTempoLeader Value="false" />
</AudioClip>
"""
    return ET.fromstring(xml)


def _req(elem: ET.Element, path: str) -> ET.Element:
    target = elem.find(path)
    if target is None:
        raise KeyError(path)
    return target


def _set(elem: ET.Element, path: str, value) -> None:
    _req(elem, path).set("Value", str(value))


def build_set(
    out_path: Path,
    tracks: list[Track],
    tempo: float,
    locators: list[tuple[float, str]],
    loop: tuple[float, float] | None = None,
    limiter: tuple[float, float] | None = None,
    clip: tuple[float, float] | None = None,
) -> None:
    """tracks をアレンジメントに並べた Live Set を out_path に書き出す。

    limiter に (ゲイン dB, シーリング dB) を渡すと、マスターの最後に Limiter を置く。
    clip に (持ち上げ量 dB, シーリング dB) を渡すと、マスターの最後に Saturator を置く。
    設定は Digital Clip で、持ち上げた音のうちシーリングを超えた分を切り落とす（dsp.hard_clip と同じ計算）。

    out_path の親フォルダを Live のプロジェクトフォルダとして扱い、
    サンプルはプロジェクト相対パス（RelativePathType=3）で参照する。
    この参照は「Ableton Project Info」フォルダが無いと解決されないので作成する。
    """
    project_dir = out_path.parent
    (project_dir / "Ableton Project Info").mkdir(parents=True, exist_ok=True)
    with gzip.open(TEMPLATE, "rb") as f:
        tree = ET.parse(f)
    live_set = _req(tree.getroot(), "LiveSet")
    tracks_el = _req(live_set, "Tracks")

    audio_tracks = tracks_el.findall("AudioTrack")
    proto = audio_tracks[0]
    for t in audio_tracks:
        tracks_el.remove(t)

    # 土台のトラックからデバイス（Channel Strip ラック）を外して素の状態にする
    devices = _req(proto, "DeviceChain/DeviceChain/Devices")
    for d in list(devices):
        devices.remove(d)
    _set(proto, "DeviceChain/AutomationLanes/AutomationLanes/AutomationLane/SelectedDevice", 0)
    _set(proto, "DeviceChain/AutomationLanes/AutomationLanes/AutomationLane/SelectedEnvelope", 0)
    _set(proto, "DeviceChain/ClipEnvelopeChooserViewState/SelectedDevice", 0)
    _set(proto, "DeviceChain/ClipEnvelopeChooserViewState/SelectedEnvelope", 0)

    next_pointee = int(_req(live_set, "NextPointeeId").get("Value", "0"))
    used_track_ids = {int(t.get("Id", "0")) for t in tracks_el}
    next_track_id = max(used_track_ids | {100}) + 1

    for index, spec in enumerate(tracks):
        el = copy.deepcopy(proto)
        el.set("Id", str(next_track_id))
        next_track_id += 1
        for node in el.iter():
            if node.tag in POINTEE_TAGS:
                node.set("Id", str(next_pointee))
                next_pointee += 1
        _set(el, "Name/EffectiveName", spec.name)
        _set(el, "Name/UserName", spec.name)
        _set(el, "Color", spec.color)
        _set(el, "DeviceChain/Mixer/Volume/Manual", repr(float(spec.volume)))
        events = _req(el, "DeviceChain/MainSequencer/Sample/ArrangerAutomation/Events")
        for clip_id, audio in enumerate(sorted(spec.clips, key=lambda c: c.start)):
            events.append(_clip_xml(clip_id, audio, tempo, project_dir))
        tracks_el.insert(index, el)

    main = _req(live_set, "MainTrack")
    master_devices = _req(main, "DeviceChain/DeviceChain/Devices")
    device = None
    if limiter is not None:
        with gzip.open(LIMITER_SOURCE, "rb") as f:
            device = copy.deepcopy(next(ET.parse(f).getroot().iter("Limiter")))
        _set(device, "Gain/Manual", repr(float(limiter[0])))
        _set(device, "Ceiling/Manual", repr(float(limiter[1])))
    if clip is not None:
        with gzip.open(SATURATOR_SOURCE, "rb") as f:
            device = _req(ET.parse(f).getroot(), "Saturator")
        # Saturator は 0 dBFS で切り落としてから出力を下げる。シーリングで切るのと同じ波形になるよう、
        # 入力の持ち上げ量にシーリングのぶんを足しておく
        _set(device, "Type/Manual", SATURATOR_DIGITAL_CLIP)
        _set(device, "PreDrive/Manual", repr(float(clip[0] - clip[1])))
        _set(device, "PostDrive/Manual", repr(float(clip[1])))
        # 切り落とす以外のことをさせない。オーバーサンプリングも切り、計算と同じ波形にする
        _set(device, "ColorOn/Manual", "false")
        _set(device, "PreDcFilter/Manual", "false")
        _set(device, "PostClip/Manual", 0)
        _set(device, "DryWet/Manual", 1)
        _set(device, "Oversampling", "false")
    if device is not None:
        device.set("Id", str(max((int(d.get("Id", "0")) for d in master_devices), default=-1) + 1))
        for node in device.iter():
            if node.tag in POINTEE_TAGS:
                node.set("Id", str(next_pointee))
                next_pointee += 1
        master_devices.append(device)

    _set(live_set, "NextPointeeId", next_pointee)

    # テンポ（手動値と、オートメーションの初期値の両方）
    tempo_el = _req(main, "DeviceChain/Mixer/Tempo")
    _set(tempo_el, "Manual", repr(float(tempo)))
    tempo_target = _req(tempo_el, "AutomationTarget").get("Id")
    for env in main.findall("AutomationEnvelopes/Envelopes/AutomationEnvelope"):
        if _req(env, "EnvelopeTarget/PointeeId").get("Value") == tempo_target:
            for ev in _req(env, "Automation/Events"):
                ev.set("Value", repr(float(tempo)))

    # セクションのロケーター
    locators_el = _req(live_set, "Locators/Locators")
    for i, (time, name) in enumerate(locators):
        loc = ET.SubElement(locators_el, "Locator", Id=str(i))
        ET.SubElement(loc, "LomId", Value="0")
        ET.SubElement(loc, "Time", Value=repr(float(time)))
        ET.SubElement(loc, "Name", Value=name)
        ET.SubElement(loc, "Annotation", Value="")
        ET.SubElement(loc, "IsSongStart", Value="false")

    if loop is not None:
        _set(live_set, "Transport/LoopStart", repr(float(loop[0])))
        _set(live_set, "Transport/LoopLength", repr(float(loop[1])))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wb") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        tree.write(f, encoding="utf-8", xml_declaration=False)
