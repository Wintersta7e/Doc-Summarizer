pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import App

// The shell's one problem notice, under the top bar on every screen: what went
// wrong, what to do about it, and Dismiss. It stays until dismissed or until
// the bridge says the problem is over. Its words can name files and quote an
// error, so all of it is plain text, and long text is cut to keep the buttons.
// A screen reader is told as it appears; when it goes, the keyboard goes back
// to where it was before it came in here.
Rectangle {
    id: banner
    objectName: "issueBanner"

    // The ConsoleBridge, passed down from the shell.
    required property var bridge
    // A button was pressed; the shell knows where each action leads.
    signal actionTriggered(string id, string arg)

    readonly property var issue: banner.bridge.issue
    readonly property bool shown: banner.issue.kind !== undefined
    readonly property string title: banner.shown ? banner.issue.title : ""
    readonly property string detail: banner.shown ? banner.issue.detail : ""
    // All it says, read from the problem in one go: a new one is never told half.
    readonly property string words: {
        const issue = banner.issue;
        if (issue.kind === undefined)
            return "";
        return issue.detail === "" ? issue.title : issue.title + ". " + issue.detail;
    }
    // There is something to tell a screen reader; the shell, always on show, tells it.
    signal announced(string words)

    readonly property Item focused: Window.activeFocusItem
    // The last control outside the banner that had the keyboard.
    property Item opener: null
    // Whether the keyboard came in here and has not gone elsewhere since.
    property bool entered: false

    function holds(item: Item): bool {
        for (let at = item; at; at = at.parent) {
            if (at === banner)
                return true;
        }
        return false;
    }
    onFocusedChanged: {
        // A button that goes away with its problem leaves the focus on no control.
        if (!banner.focused?.activeFocusOnTab)
            return;
        banner.entered = banner.holds(banner.focused);
        if (!banner.entered)
            banner.opener = banner.focused;
    }
    onShownChanged: {
        if (banner.shown || !banner.entered)
            return;
        banner.entered = false;
        const back = banner.opener?.visible && banner.opener.enabled ? banner.opener : dismiss.nextItemInFocusChain(true);
        back.forceActiveFocus(Qt.TabFocusReason);
    }
    onWordsChanged: {
        if (banner.words !== "")
            banner.announced(banner.words);
    }

    visible: banner.shown
    implicitHeight: row.implicitHeight + 20
    color: Theme.block

    Accessible.role: Accessible.AlertMessage
    Accessible.name: banner.words

    Rectangle {
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        width: 3
        color: Theme.statusWarn
    }
    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: 1
        color: Theme.line2
    }

    RowLayout {
        id: row
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        anchors.leftMargin: 22
        anchors.rightMargin: 16
        spacing: 8

        ColumnLayout {
            Layout.fillWidth: true
            Layout.rightMargin: 8
            spacing: 3
            Text {
                Layout.fillWidth: true
                text: banner.title
                textFormat: Text.PlainText
                color: Theme.ink
                font.family: Theme.body
                font.pixelSize: 14
                font.weight: Font.Medium
                wrapMode: Text.Wrap
                maximumLineCount: 2
                elide: Text.ElideRight
            }
            Text {
                Layout.fillWidth: true
                visible: banner.detail !== ""
                text: banner.detail
                textFormat: Text.PlainText
                color: Theme.text
                font.family: Theme.body
                font.pixelSize: 13
                wrapMode: Text.Wrap
                maximumLineCount: 3
                elide: Text.ElideRight
            }
        }
        Repeater {
            model: banner.shown ? banner.issue.actions : []
            ConsoleButton {
                required property var modelData
                objectName: "issueAction_" + modelData.id
                text: modelData.label
                onClicked: banner.actionTriggered(modelData.id, modelData.arg)
            }
        }
        ConsoleButton {
            id: dismiss
            objectName: "issueDismiss"
            text: "Dismiss"
            onClicked: banner.bridge.dismissIssue()
        }
    }
}
