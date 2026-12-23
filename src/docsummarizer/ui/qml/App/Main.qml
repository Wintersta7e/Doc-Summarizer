pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import QtQuick.Layouts
import QtQuick.Shapes
import App

// Application shell: persistent top bar + LCARS rail + a screen Loader, with the
// first-run panel on top. Every screen fits the minimum size, which a 1366x768
// laptop at 125 % scaling still has room for. The loader shows the window, once
// it has sized it to the screen; the size here is the design's.
ApplicationWindow {
    id: win
    visible: false
    width: 1240
    height: 760
    minimumWidth: 1000
    minimumHeight: 520
    title: "DocSummarizer — Abstract Console"
    color: Theme.pageBg

    // NB: not "screen" — ApplicationWindow already defines a `screen` (QScreen).
    // The ConsoleBridge, handed in by the loader; every screen gets it from here.
    required property var bridge

    property string activeScreen: "summary"

    // Restore the persisted appearance on launch (was previously always dark).
    Component.onCompleted: Theme.applyMode(win.bridge.appearance)

    // Carry out a problem's action; false for an id nothing here knows.
    function runIssueAction(id: string, arg: string): bool {
        switch (id) {
        case "choose-file":
            win.activeScreen = "summary";
            summaryScreen.chooseFile();
            return true;
        case "save-elsewhere":
            win.activeScreen = "summary";
            summaryScreen.openSaveDialog("failed");
            return true;
        case "choose-model":
            win.activeScreen = "config";
            configScreen.showModels();
            return true;
        case "open-config":
            win.activeScreen = "config";
            if (win.bridge.issue.kind === "gpu-fallback")
                configScreen.showGraphics();
            else
                configScreen.showModels();
            return true;
        case "download-model":
        case "retry-download":
        case "repair-model":
            win.bridge.beginDownload(arg);
            return true;
        case "use-model":
            win.bridge.selectModel(arg);
            return true;
        case "summarize-again":
            summaryScreen.summarizeAgain();
            return true;
        case "open-log-folder":
            win.bridge.openLogFolder();
            return true;
        case "choose-folder":
            folderDialog.open();
            return true;
        case "use-default-folder":
            win.bridge.setModelsDir("");
            return true;
        case "use-previous-folder":
            win.bridge.setModelsDir(arg);
            return true;
        }
        return false;
    }

    FolderDialog {
        id: folderDialog
        title: "Choose the models folder"
        onAccepted: win.bridge.setModelsDir(selectedFolder.toString())
    }

    // Radial page vignette (lighter at top-center, darkening to the edges).
    Shape {
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeWidth: -1
            fillGradient: RadialGradient {
                centerX: win.width / 2
                centerY: -win.height * 0.18
                centerRadius: win.width * 0.95
                focalX: win.width / 2
                focalY: -win.height * 0.18
                GradientStop {
                    position: 0.0
                    color: Theme.pageTop
                }
                GradientStop {
                    position: 0.56
                    color: Theme.pageBg
                }
                GradientStop {
                    position: 1.0
                    color: Theme.pageBottom
                }
            }
            startX: 0
            startY: 0
            PathLine {
                x: win.width
                y: 0
            }
            PathLine {
                x: win.width
                y: win.height
            }
            PathLine {
                x: 0
                y: win.height
            }
        }
    }

    // Faint 40px instrument grid.
    Canvas {
        id: gridCanvas
        anchors.fill: parent
        onWidthChanged: requestPaint()
        onHeightChanged: requestPaint()
        Connections {
            target: Theme
            function onDarkChanged() {
                gridCanvas.requestPaint();
            }
        }
        onPaint: {
            var ctx = getContext("2d");
            ctx.clearRect(0, 0, width, height);
            ctx.strokeStyle = Theme.dark ? "rgba(111,195,216,0.03)" : "rgba(40,80,100,0.05)";
            ctx.lineWidth = 1;
            for (let x = 40; x < width; x += 40) {
                ctx.beginPath();
                ctx.moveTo(x, 0);
                ctx.lineTo(x, height);
                ctx.stroke();
            }
            for (let y = 40; y < height; y += 40) {
                ctx.beginPath();
                ctx.moveTo(0, y);
                ctx.lineTo(width, y);
                ctx.stroke();
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0
        // Inert behind the modal first-run overlay.
        enabled: !firstRun.holdsFocus

        TopBar {
            id: topBar
            // Every announcement is made here: what tells the news may be out of sight.
            Accessible.role: Accessible.Pane
            Accessible.name: "Status"
            Layout.fillWidth: true
            bridge: win.bridge
        }

        IssueBanner {
            Layout.fillWidth: true
            bridge: win.bridge
            onActionTriggered: (id, arg) => win.runIssueAction(id, arg)
            onAnnounced: words => topBar.Accessible.announce(words, Accessible.Assertive)
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            Rail {
                Layout.fillHeight: true
                currentScreen: win.activeScreen
                onNavigate: name => win.activeScreen = name
            }

            // StackLayout (not a Loader) so each screen stays alive across
            // navigation — switching tabs no longer discards the generated
            // summary, search state, or scroll position. A screen out of sight is
            // off, so none of its controls has the keyboard; the one that had it
            // gets it back with its screen, unless another has taken it since.
            StackLayout {
                id: stack
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: {
                    switch (win.activeScreen) {
                    case "extract":
                        return 1;
                    case "batch":
                        return 2;
                    case "config":
                        return 3;
                    default:
                        return 0;
                    }
                }
                SummaryScreen {
                    id: summaryScreen
                    enabled: summaryScreen.visible
                    bridge: win.bridge
                    onIssueAction: (id, arg) => win.runIssueAction(id, arg)
                    onAnnounced: words => topBar.Accessible.announce(words, Accessible.Polite)
                }
                ExtractScreen {
                    id: extractScreen
                    enabled: extractScreen.visible
                    bridge: win.bridge
                }
                BatchScreen {
                    id: batchScreen
                    enabled: batchScreen.visible
                    bridge: win.bridge
                }
                ConfigScreen {
                    id: configScreen
                    enabled: configScreen.visible
                    bridge: win.bridge
                }
            }
        }
    }

    // The first-run panel: shown once, on a first launch with no model.
    FirstRunOverlay {
        id: firstRun
        objectName: "firstRunOverlay"
        anchors.fill: parent
        bridge: win.bridge
        shown: win.bridge.firstRun.visible
        visible: shown
        fallbackFocus: stack.children[stack.currentIndex]
    }

    Toast {
        id: toast
        onAnnounced: words => topBar.Accessible.announce(words, Accessible.Polite)
    }
    Connections {
        target: win.bridge
        function onToast(message) {
            toast.show(message);
        }
    }
}
