pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls.Basic
import App

// First-run overlay: a scrim over the whole shell with a panel that offers the
// model this computer fits — its size, its source and the space it needs —
// before anything downloads, and the actions its download state allows:
// download, resume, use a model file already on disk, or Not now, which hands
// the app back. Download waits up to `recommendationWaitMs` for the hardware
// check, so a quick click fetches the model the card names. The panel always
// fits the window; what it holds scrolls in it when the window is too short.
Item {
    id: screen

    // The ConsoleBridge, passed down from Main.qml.
    required property var bridge

    property bool shown: true
    // How long Download waits for the recommended model before offering the default.
    property int recommendationWaitMs: 3000
    property bool waited: false
    // True while the overlay is modal: the shell behind binds `enabled` to its
    // opposite, so Tab and Shift+Tab reach only the overlay's controls.
    property bool holdsFocus: false
    // The control that had focus when the overlay opened; it gets focus back.
    property Item opener: null
    // Where focus goes on close when no control had it at open: the first
    // control after this item.
    property Item fallbackFocus: null

    readonly property var info: screen.bridge.downloadInfo
    readonly property var pick: screen.bridge.firstRun
    readonly property string phase: screen.info.state
    readonly property bool transferring: screen.phase === "downloading" || screen.phase === "importing"
    readonly property real fraction: screen.info.bytesTotal > 0 ? Math.min(1, screen.info.bytesDone / screen.info.bytesTotal) : 0

    function gb(bytes: real): string {
        return (bytes / 1e9).toFixed(1);
    }

    function progressLine(): string {
        const parts = [screen.gb(screen.info.bytesDone) + " of " + screen.gb(screen.info.bytesTotal) + " GB"];
        if (screen.info.rate > 0)
            parts.push((screen.info.rate / 1e6).toFixed(1) + " MB/s");
        if (screen.info.etaSeconds >= 0)
            parts.push(Math.ceil(screen.info.etaSeconds / 60) + " min left");
        return parts.join(" · ");
    }

    function holdFocus() {
        const focused = Window.activeFocusItem;
        screen.opener = focused && focused.activeFocusOnTab ? focused : null;
        screen.holdsFocus = true;
        actions.focusFirst();
    }

    function releaseFocus() {
        screen.holdsFocus = false;
        if (screen.opener) {
            screen.opener.forceActiveFocus(Qt.TabFocusReason);
        } else if (screen.fallbackFocus) {
            const next = screen.fallbackFocus.nextItemInFocusChain(true);
            if (next)
                next.forceActiveFocus(Qt.TabFocusReason);
        }
        screen.opener = null;
    }

    onShownChanged: screen.shown ? screen.holdFocus() : screen.releaseFocus()
    Component.onCompleted: {
        if (screen.shown)
            screen.holdFocus();
    }

    visible: screen.shown && opacity > 0
    opacity: screen.shown ? 1 : 0
    Behavior on opacity {
        NumberAnimation {
            duration: 180
        }
    }

    // The recommendation hold: Download is live once the pick arrives or this ends.
    Timer {
        interval: screen.recommendationWaitMs
        running: screen.shown
        onTriggered: screen.waited = true
    }

    // Full-bleed dimming scrim. Swallows clicks so the console behind stays
    // inert while the overlay is up.
    Rectangle {
        anchors.fill: parent
        color: Theme.overlay
        MouseArea {
            anchors.fill: parent
            hoverEnabled: true
            preventStealing: true
        }
    }

    // Centered panel ----------------------------------------------------- //
    Rectangle {
        id: panel
        objectName: "firstRunPanel"
        anchors.centerIn: parent
        width: Math.min(520, screen.width - 48)
        height: Math.min(panelCol.implicitHeight + 56, screen.height - 12)
        radius: 6
        color: Theme.shellTop
        border.width: 1
        border.color: Theme.line2

        Flickable {
            id: scroller
            // The control the keyboard reached is scrolled into the panel.
            readonly property Item focusedItem: screen.Window.activeFocusItem

            function revealFocused() {
                let above = scroller.focusedItem;
                while (above !== null && above !== panelCol)
                    above = above.parent;
                if (above === null)
                    return;
                const margin = 12;
                const top = scroller.focusedItem.mapToItem(scroller.contentItem, 0, 0).y - margin;
                const bottom = top + scroller.focusedItem.height + 2 * margin;
                if (top < scroller.contentY)
                    scroller.contentY = Math.max(0, top);
                else if (bottom > scroller.contentY + scroller.height)
                    scroller.contentY = Math.min(scroller.contentHeight, bottom) - scroller.height;
            }

            onFocusedItemChanged: scroller.revealFocused()
            onHeightChanged: scroller.revealFocused()
            onContentHeightChanged: scroller.revealFocused()

            anchors.fill: parent
            anchors.margins: 1
            clip: true
            contentWidth: width
            contentHeight: panelCol.implicitHeight + 54
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {
                policy: ScrollBar.AlwaysOn
                visible: scroller.contentHeight > scroller.height
            }

            ColumnLayout {
                id: panelCol
                x: 27
                y: 27
                width: scroller.width - 54
                spacing: 14

                Text {
                    text: "INITIALIZE LOCAL CORE"
                    color: Theme.label2
                    font.family: Theme.mono
                    font.pixelSize: 10
                    font.letterSpacing: 2.4
                }

                Text {
                    Layout.fillWidth: true
                    text: "First-run setup"
                    color: Theme.ink
                    font.family: Theme.serif
                    font.pixelSize: 32
                    wrapMode: Text.WordWrap
                }

                Text {
                    Layout.fillWidth: true
                    text: "DocSummarizer runs entirely offline. It needs one language model on this " + "computer: download it once, or use a model file you already have. " + "Nothing you summarize leaves your device."
                    color: Theme.text
                    font.family: Theme.body
                    font.pixelSize: 15
                    lineHeight: 1.35
                    wrapMode: Text.WordWrap
                }

                // Model card ----------------------------------------------- //
                Rectangle {
                    Layout.fillWidth: true
                    radius: 4
                    color: Theme.block
                    border.width: 1
                    border.color: Theme.line
                    implicitHeight: cardRow.implicitHeight + 28

                    RowLayout {
                        id: cardRow
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.leftMargin: 16
                        anchors.rightMargin: 16
                        spacing: 12

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 5
                            Text {
                                objectName: "firstRunModel"
                                Layout.fillWidth: true
                                text: screen.info.name
                                textFormat: Text.PlainText
                                color: Theme.inkSoft
                                font.family: Theme.serif
                                font.pixelSize: 19
                                elide: Text.ElideRight
                            }
                            Text {
                                objectName: "firstRunSize"
                                Layout.fillWidth: true
                                text: screen.gb(screen.info.bytesTotal) + " GB · one-time download" + (screen.info.host !== "" ? " from " + screen.info.host : "")
                                color: Theme.faint
                                font.family: Theme.mono
                                font.pixelSize: 11
                                font.letterSpacing: 0.6
                                wrapMode: Text.WordWrap
                            }
                        }

                        Text {
                            visible: screen.transferring
                            text: Math.round(100 * screen.fraction) + "%"
                            color: Theme.accent
                            font.family: Theme.mono
                            font.pixelSize: 26
                            Layout.alignment: Qt.AlignVCenter
                        }
                    }
                }

                Text {
                    objectName: "firstRunHardware"
                    Layout.fillWidth: true
                    visible: screen.pick.recommendedId !== ""
                    text: "Recommended for this computer: " + (screen.pick.device !== "" ? screen.pick.device + " · " : "") + Math.round(screen.pick.ramTotalBytes / 1073741824) + " GB memory"
                    color: Theme.label
                    font.family: Theme.ui
                    font.pixelSize: 12
                    wrapMode: Text.WordWrap
                }

                Text {
                    objectName: "firstRunBelowMinimum"
                    Layout.fillWidth: true
                    visible: screen.pick.belowMinimum
                    text: "This computer has less memory than this model asks for. It may run slowly; summaries still work."
                    color: Theme.brass
                    font.family: Theme.body
                    font.pixelSize: 13
                    wrapMode: Text.WordWrap
                }

                Text {
                    objectName: "firstRunDisk"
                    Layout.fillWidth: true
                    visible: screen.info.diskNeeded > 0 && !screen.transferring
                    text: "Needs " + screen.gb(screen.info.diskNeeded) + " GB · " + screen.gb(screen.info.diskFree) + " GB free"
                    color: screen.info.diskFree >= screen.info.diskNeeded ? Theme.faint : Theme.statusError
                    font.family: Theme.mono
                    font.pixelSize: 11
                    font.letterSpacing: 0.6
                }

                ProgressBar {
                    Layout.fillWidth: true
                    visible: screen.transferring || screen.phase === "verifying"
                    indeterminate: screen.phase === "verifying"
                    from: 0
                    to: 1
                    value: screen.fraction
                }

                Text {
                    objectName: "firstRunProgress"
                    Layout.fillWidth: true
                    visible: screen.transferring || screen.phase === "verifying"
                    text: screen.phase === "verifying" ? "Checking the model file…" : screen.progressLine()
                    color: Theme.faint
                    font.family: Theme.mono
                    font.pixelSize: 11
                    font.letterSpacing: 0.6
                    wrapMode: Text.WordWrap
                }

                Text {
                    objectName: "firstRunError"
                    Layout.fillWidth: true
                    visible: screen.phase === "failed" && screen.info.error !== ""
                    text: screen.info.error
                    textFormat: Text.PlainText
                    color: Theme.statusError
                    font.family: Theme.body
                    font.pixelSize: 13
                    wrapMode: Text.WordWrap
                }

                AcquisitionActions {
                    id: actions
                    Layout.fillWidth: true
                    bridge: screen.bridge
                    info: screen.info
                    inPanel: true
                    holdDownload: screen.pick.recommendedId === "" && !screen.waited
                }
            }
        }
    }
}
